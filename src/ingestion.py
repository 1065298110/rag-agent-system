"""
ingestion.py — 文档摄入模块

职责：
  1. 加载PDF并按页提取文本（保留页码 metadata）
  2. 滑动窗口分块（chunk_size=512 tokens，overlap=50）
  3. 分批调用智谱 embedding-3 API（每批最多50条）
  4. 构建 FAISS 向量索引并持久化到本地
  5. 同步持久化 chunks 列表（pickle）供检索模块使用

依赖：
  pip install pypdf faiss-cpu openai rank_bm25 jieba tqdm python-dotenv
"""

import os
import re
import time
import pickle
import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple

import faiss
import numpy as np
from pypdf import PdfReader
from openai import OpenAI
from tqdm import tqdm
from dotenv import load_dotenv

# ──────────────────────────────────────────────
# 全局配置
# ──────────────────────────────────────────────

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# 智谱 OpenAI 兼容客户端
# 设为模块级单例，避免每次调用都重新创建连接（节省握手开销）
_client: OpenAI | None = None


def get_client() -> OpenAI:
    """懒初始化智谱 API 客户端（单例）。"""
    global _client
    if _client is None:
        api_key = os.getenv("ZHIPUAI_API_KEY")
        if not api_key:
            raise EnvironmentError("环境变量 ZHIPUAI_API_KEY 未设置，请检查 .env 文件。")
        _client = OpenAI(
            api_key=api_key,
            base_url="https://open.bigmodel.cn/api/paas/v4/",
        )
    return _client


# ──────────────────────────────────────────────
# Step 1：PDF 加载
# ──────────────────────────────────────────────

def load_pdf(pdf_path: str) -> List[Dict[str, Any]]:
    """
    加载 PDF 文件，逐页提取文本。

    Args:
        pdf_path: PDF 文件路径。

    Returns:
        pages: [{"page": int, "text": str}, ...]
        页码从 1 开始，与 PDF 实际页码对应。
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF 文件不存在：{pdf_path}")

    reader = PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""   # 某些扫描页无文字层，返回 None，此处兜底为空串
        text = _clean_text(text)
        if text.strip():
            # 只保存有实际内容的页，跳过纯空白页（如分隔页、图片页）
            pages.append({"page": i + 1, "text": text})

    logger.info(f"加载完成：{pdf_path.name}，共 {len(pages)} 页有效内容。")
    return pages


def _clean_text(text: str) -> str:
    """基础文本清洗：合并多余空白，保留换行结构。"""
    text = re.sub(r"\s+", " ", text)      # 多空格 → 单空格（PDF 提取常产生大量连续空白）
    text = re.sub(r"\n{3,}", "\n\n", text) # 多空行 → 最多两行（保持段落感，不要完全消除换行）
    return text.strip()


# ──────────────────────────────────────────────
# Step 2：文本分块
# ──────────────────────────────────────────────

def chunk_pages(
    pages: List[Dict[str, Any]],
    chunk_size: int = 512,
    chunk_overlap: int = 50,
) -> List[Dict[str, Any]]:
    """
    对每页文本做滑动窗口分块（按字符数切割，适配中英文混合场景）。

    策略：
      - 优先在句子边界（.!?\\n）处切割，避免断句。
      - 若找不到合适边界，则硬切。
      - overlap 保留上一块末尾若干字符，维持上下文连贯性。

    Args:
        pages:         load_pdf() 返回的页列表。
        chunk_size:    每块目标字符数，默认 512。
        chunk_overlap: 相邻块重叠字符数，默认 50。

    Returns:
        chunks: [
            {
                "chunk_id":  str,   # "{页码}-{块序号}"
                "text":      str,   # 块文本
                "page":      int,   # 来源页码
                "chunk_idx": int,   # 该页内第几块（从 0 开始）
            },
            ...
        ]
    """
    # ── 关键设计决策：为什么是 512 字符？ ──
    # embedding-3 模型上限约 8192 token，512 字符约合 300-400 token，
    # 既充分利用模型上下文窗口，又保证每个 chunk 足够"聚焦"——
    # 过大的 chunk 会包含多个主题，导致向量"语义模糊"，降低检索精度。

    chunks = []
    for page_info in pages:
        page_num = page_info["page"]
        text = page_info["text"]
        page_chunks = _sliding_window_split(text, chunk_size, chunk_overlap)

        for idx, chunk_text in enumerate(page_chunks):
            chunks.append(
                {
                    "chunk_id":  f"{page_num}-{idx}",   # 格式：页码-块序号，便于溯源
                    "text":      chunk_text,
                    "page":      page_num,
                    "chunk_idx": idx,
                }
            )

    logger.info(f"分块完成：共 {len(chunks)} 个 chunk（size={chunk_size}, overlap={chunk_overlap}）。")
    return chunks


# ──────────────────────────────────────────────
# Step 2.5：噪音 chunk 过滤
# ──────────────────────────────────────────────

def filter_chunks(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    过滤三类噪音 chunk，返回清洗后的列表并打印统计。

    过滤规则：
      1. 目录页噪音：点号占比 > 20%（如 ". . . . . . . . . 9"）
      2. 内容过短：有效字符数 < 50（页眉、孤立标题等）

    Args:
        chunks: chunk_pages() 返回的原始列表。

    Returns:
        过滤后的 chunk 列表。
    """
    before = len(chunks)
    kept: List[Dict[str, Any]] = []
    drop_reasons: Dict[str, int] = {"toc_dots": 0, "too_short": 0}

    for c in chunks:
        text = c["text"]

        # 规则1：目录噪音——连续点号占比超过 20%
        # PDF 目录页通常是 "章节名 . . . . . . 页码" 格式，点号密集
        # 这类 chunk 几乎没有语义内容，embedding 会产生噪声向量
        if len(text) > 0 and text.count(".") / len(text) > 0.2:
            drop_reasons["toc_dots"] += 1
            continue

        # 规则2：内容过短（< 50 字符）
        # 过短的 chunk 通常是页眉/页脚/孤立标题，缺乏足够语义信息，
        # 检索时会稀释相关性，且占用宝贵的 top-k 位置
        if len(text.strip()) < 50:
            drop_reasons["too_short"] += 1
            continue

        kept.append(c)

    after = len(kept)
    logger.info(
        f"Chunk 过滤完成：{before} → {after}（去除 {before - after} 条）"
        f" | 目录噪音={drop_reasons['toc_dots']}，过短={drop_reasons['too_short']}"
    )
    return kept


def _sliding_window_split(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> List[str]:
    """
    核心滑动窗口切割函数。

    先将文本按句子分组，再累积到 chunk_size，
    相邻块之间保留 overlap 字符的重叠。
    """
    # 以句子边界切分原始文本
    # (?<=[.!?\n]) 是"向后看断言"：只在这些标点之后切割，不破坏标点本身
    sentences = re.split(r"(?<=[.!?\n])\s*", text)
    sentences = [s.strip() for s in sentences if s.strip()]

    result: List[str] = []
    current_chars: List[str] = []  # 当前块的句子列表
    current_len = 0

    for sentence in sentences:
        sentence_len = len(sentence)

        # 若当前块已满，先存档，再携带 overlap 继续
        if current_len + sentence_len > chunk_size and current_chars:
            chunk_text = " ".join(current_chars)
            result.append(chunk_text)

            # ── 为什么需要 overlap=50？ ──
            # 当一个概念跨越两个 chunk 的边界时（例如一句话被截断），
            # overlap 让两个相邻 chunk 都能看到边界处的上下文，
            # 避免检索时因边界截断而完全错过相关内容。
            # 50 字符约为 1-2 个短句，足以保持语义衔接而不过度冗余。
            overlap_text = chunk_text[-chunk_overlap:] if chunk_overlap > 0 else ""
            current_chars = [overlap_text] if overlap_text else []
            current_len = len(overlap_text)

        current_chars.append(sentence)
        current_len += sentence_len + 1  # +1 计入句子之间的空格

    # 处理最后一块（循环结束后 current_chars 可能还有剩余内容）
    if current_chars:
        result.append(" ".join(current_chars))

    # 兜底：若整段文本未超过 chunk_size，直接返回（不会进入上面的 if 分支）
    if not result:
        result = [text]

    return result


# ──────────────────────────────────────────────
# Step 3：批量 Embedding
# ──────────────────────────────────────────────

def embed_chunks(
    chunks: List[Dict[str, Any]],
    batch_size: int = 50,
    model: str = "embedding-3",
    retry_delay: float = 2.0,
) -> np.ndarray:
    """
    分批调用智谱 embedding-3 API，返回所有 chunk 的向量矩阵。

    智谱限制：单次请求最多 64 条，此处保守取 50。
    遇到速率限制（429）时自动等待重试。

    Args:
        chunks:      chunk_pages() 返回的列表。
        batch_size:  每批提交的条数，默认 50。
        model:       Embedding 模型名称。
        retry_delay: 遇到 API 限速时的等待秒数。

    Returns:
        embeddings: shape (N, D) 的 float32 numpy 数组，N=chunk 数，D=向量维度。
    """
    # ── 为什么 batch_size=50 而不是 64？ ──
    # 智谱官方上限是 64 条/次，但 API 可能在高峰期对接近上限的请求更严格限速。
    # 取 50 留有余量，减少 429 触发频率，用轻微效率损失换取稳定性。

    client = get_client()
    texts = [c["text"] for c in chunks]
    all_embeddings: List[List[float]] = []

    batches = [texts[i: i + batch_size] for i in range(0, len(texts), batch_size)]
    logger.info(f"开始 Embedding：{len(texts)} 条，分 {len(batches)} 批，每批 {batch_size} 条。")

    for batch_idx, batch in enumerate(tqdm(batches, desc="Embedding")):
        success = False
        attempts = 0
        while not success:
            try:
                response = client.embeddings.create(model=model, input=batch)
                # API 响应中 data 列表的顺序不保证与输入一致，
                # 必须按 index 字段重新排序，确保向量和文本顺序对应
                batch_vectors = [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
                all_embeddings.extend(batch_vectors)
                success = True
            except Exception as e:
                attempts += 1
                if attempts > 5:
                    raise RuntimeError(f"Batch {batch_idx} 连续失败 5 次，终止。最后错误：{e}")
                logger.warning(f"Batch {batch_idx} 请求失败（{e}），{retry_delay}s 后重试（第 {attempts} 次）…")
                # 指数退避：第1次等2s，第2次等4s，第3次等6s……
                # 避免在 API 限速时持续轰炸，给服务端恢复时间
                time.sleep(retry_delay * attempts)

    embeddings = np.array(all_embeddings, dtype=np.float32)
    logger.info(f"Embedding 完成：矩阵形状 {embeddings.shape}。")
    return embeddings


# ──────────────────────────────────────────────
# Step 4：FAISS 索引构建与持久化
# ──────────────────────────────────────────────

def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    """
    构建 FAISS 内积（Inner Product）索引。

    因为智谱 embedding-3 向量已做 L2 归一化，
    内积等价于余弦相似度，无需额外归一化步骤。

    Args:
        embeddings: shape (N, D) 的 float32 向量矩阵。

    Returns:
        index: 已添加所有向量的 FAISS IndexFlatIP 对象。
    """
    # ── 为什么选 IndexFlatIP 而不是 IndexFlatL2？ ──
    #
    # L2 距离（欧式距离）：度量两个向量在空间中的"绝对距离"。
    # Inner Product（内积）：当向量经过 L2 归一化后，内积 = 向量夹角的余弦值。
    #
    # 余弦相似度只关注方向（语义相似性），不受向量模长影响，
    # 更适合语义检索任务。智谱 embedding-3 的输出是归一化向量，
    # 所以 IndexFlatIP 得到的是余弦相似度分数（范围 [-1, 1]，越大越相似）。
    #
    # IndexFlat* 系列不做量化压缩，是精确搜索（穷举比较所有向量），
    # 对于几千至几万条向量的规模完全够用，精度最高。
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # Inner Product = 余弦相似度（向量已归一化）
    index.add(embeddings)
    logger.info(f"FAISS 索引构建完成：维度={dim}，向量数={index.ntotal}。")
    return index


def save_index(
    index: faiss.Index,
    chunks: List[Dict[str, Any]],
    index_path: str = "rag_index.faiss",
    chunks_path: str = "rag_chunks.pkl",
) -> None:
    """
    将 FAISS 索引和 chunks 元数据持久化到本地文件。

    Args:
        index:       build_faiss_index() 返回的索引。
        chunks:      chunk_pages() 返回的 chunk 列表（含 metadata）。
        index_path:  FAISS 索引保存路径。
        chunks_path: chunks pickle 保存路径。
    """
    # FAISS 有自己的二进制序列化格式，不使用 pickle
    faiss.write_index(index, index_path)

    # ── 为什么用 pickle 存 chunks 而不是 JSON？ ──
    # pickle 可以直接序列化 Python 原生对象（列表、字典、整数），
    # 无需做任何类型转换，读写速度快，代码简洁。
    # 代价是：pickle 文件只能被 Python 读取，且有安全风险（不能加载来源不明的 pkl 文件）。
    # 对于本地开发场景，pickle 是最方便的选择。
    with open(chunks_path, "wb") as f:
        pickle.dump(chunks, f)
    logger.info(f"索引已保存：{index_path}  |  Chunks 已保存：{chunks_path}")


def load_index(
    index_path: str = "rag_index.faiss",
    chunks_path: str = "rag_chunks.pkl",
) -> Tuple[faiss.Index, List[Dict[str, Any]]]:
    """
    从本地加载 FAISS 索引和 chunks 元数据。

    Args:
        index_path:  FAISS 索引文件路径。
        chunks_path: chunks pickle 文件路径。

    Returns:
        (index, chunks) 元组。
    """
    if not Path(index_path).exists():
        raise FileNotFoundError(f"索引文件不存在：{index_path}，请先运行 ingest() 构建索引。")
    if not Path(chunks_path).exists():
        raise FileNotFoundError(f"Chunks 文件不存在：{chunks_path}，请先运行 ingest() 构建索引。")

    index = faiss.read_index(index_path)
    with open(chunks_path, "rb") as f:
        chunks = pickle.load(f)

    logger.info(f"索引加载完成：{index.ntotal} 个向量，{len(chunks)} 个 chunk。")
    return index, chunks


# ──────────────────────────────────────────────
# Step 5：一键摄入入口
# ──────────────────────────────────────────────

def ingest(
    pdf_path: str,
    index_path: str = "rag_index.faiss",
    chunks_path: str = "rag_chunks.pkl",
    chunk_size: int = 512,
    chunk_overlap: int = 50,
    batch_size: int = 50,
    force_rebuild: bool = False,
) -> Tuple[faiss.Index, List[Dict[str, Any]]]:
    """
    完整摄入 pipeline：PDF → 分块 → Embedding → FAISS 索引 → 持久化。

    若索引文件已存在且 force_rebuild=False，直接加载缓存，跳过重建。

    Args:
        pdf_path:      PDF 文件路径。
        index_path:    FAISS 索引保存/加载路径。
        chunks_path:   chunks pickle 保存/加载路径。
        chunk_size:    分块大小（字符数），默认 512。
        chunk_overlap: 分块重叠（字符数），默认 50。
        batch_size:    Embedding 每批条数，默认 50。
        force_rebuild: 是否强制重建索引（忽略缓存），默认 False。

    Returns:
        (index, chunks) 元组，可直接传给 retrieval 模块使用。
    """
    # ── 缓存策略：摄入是最耗时的步骤（调用 N 批 embedding API） ──
    # 每次启动服务时如果都重建，要花几分钟等待。
    # 缓存命中时直接加载磁盘文件，启动只需几秒。
    # force_rebuild=True 用于文档更新后强制重建。
    if not force_rebuild and Path(index_path).exists() and Path(chunks_path).exists():
        logger.info("检测到已有索引缓存，跳过重建（传入 force_rebuild=True 可强制重建）。")
        return load_index(index_path, chunks_path)

    # 全量重建流程（五步 pipeline）
    logger.info("===== 开始文档摄入 =====")
    pages = load_pdf(pdf_path)                                         # Step 1: 提取页文本
    chunks = chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)  # Step 2: 分块
    chunks = filter_chunks(chunks)                                     # Step 2.5: 过滤噪音
    embeddings = embed_chunks(chunks, batch_size=batch_size)           # Step 3: 向量化
    index = build_faiss_index(embeddings)                              # Step 4: 建索引
    save_index(index, chunks, index_path, chunks_path)                 # Step 5: 持久化
    logger.info("===== 文档摄入完成 =====")

    return index, chunks


# ──────────────────────────────────────────────
# 单独运行时的快速测试
# ──────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    pdf = sys.argv[1] if len(sys.argv) > 1 else "data/llama2.pdf"
    index, chunks = ingest(
        pdf_path=pdf,
        index_path="data/rag_index.faiss",
        chunks_path="data/rag_chunks.pkl",
    )
    print(f"\n✓ 摄入完成：{len(chunks)} 个 chunk，FAISS 向量数 {index.ntotal}")
    print(f"  示例 chunk[0]: page={chunks[0]['page']}, text[:80]={chunks[0]['text'][:80]!r}")
