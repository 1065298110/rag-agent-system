"""
retrieval.py — 多策略检索模块

三种检索策略：
  1. 纯向量检索（FAISS Inner Product）
  2. 纯关键词检索（BM25 + jieba 中文分词）
  3. 混合检索（RRF 融合，k=60）

TODO: 由 week4 任务实现完整逻辑。
"""

from __future__ import annotations

import os
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


# ── 为什么要定义 Document dataclass？ ──
# 不同检索策略（向量、BM25、HyDE、Reranker）的原始返回格式各不相同。
# 统一封装成 Document 对象后，generation.py 只需面向一种数据格式编程，
# 不需要关心来自哪条检索路径——这是"依赖倒置"原则的体现。
@dataclass
class Document:
    """统一检索结果格式。"""
    page_content: str                               # chunk 的正文内容
    metadata: Dict[str, Any] = field(default_factory=dict)  # 页码、得分、来源策略等附加信息

    def __repr__(self) -> str:
        return f"Document(page={self.metadata.get('page')}, source={self.metadata.get('source')}, text={self.page_content[:60]!r}…)"


def _to_document(chunk: Dict[str, Any], **extra_meta) -> Document:
    """将内部 chunk dict 转换为 Document，extra_meta 合并进 metadata。"""
    metadata = {
        "page":      chunk["page"],       # 来源页码（用于展示引用）
        "chunk_id":  chunk["chunk_id"],   # 格式："{page}-{idx}"，唯一标识
        "chunk_idx": chunk["chunk_idx"],  # 页内块序号（RRF 去重时用到）
    }
    metadata.update(extra_meta)   # 将 score、rank、source 等检索策略相关字段合并进来
    return Document(page_content=chunk["text"], metadata=metadata)


def get_client() -> OpenAI:
    """获取智谱 API 客户端。"""
    return OpenAI(
        api_key=os.getenv("ZHIPUAI_API_KEY"),
        base_url="https://open.bigmodel.cn/api/paas/v4/",
    )


def embed_query(query: str, model: str = "embedding-3") -> np.ndarray:
    """
    将查询文本转为 embedding 向量。

    Args:
        query: 查询字符串。
        model: 使用的 embedding 模型。

    Returns:
        shape (1, D) 的 float32 向量。
    """
    client = get_client()
    response = client.embeddings.create(model=model, input=[query])
    # reshape(1, -1)：将 1D 向量 (D,) 变成 2D 矩阵 (1, D)，
    # 因为 FAISS index.search() 要求输入是二维矩阵（批量查询格式）
    vec = np.array(response.data[0].embedding, dtype=np.float32).reshape(1, -1)
    return vec


def vector_search(
    query: str,
    index: faiss.Index,
    chunks: List[Dict[str, Any]],
    top_k: int = 5,
) -> List[Document]:
    """
    纯向量检索。

    Args:
        query:  查询文本。
        index:  FAISS 索引。
        chunks: chunk 元数据列表。
        top_k:  返回 top-k 结果。

    Returns:
        List[Document]，metadata 含 page、chunk_id、score、rank、source。
    """
    query_vec = embed_query(query)
    # index.search 返回 (scores, indices) 各为 shape (1, top_k) 的矩阵
    # scores[0] 是相似度分数数组，indices[0] 是 chunk 在列表中的索引数组
    scores, indices = index.search(query_vec, top_k)

    results = []
    for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
        if idx == -1:
            # FAISS 在候选数不足 top_k 时会用 -1 填充，需要跳过
            continue
        doc = _to_document(chunks[idx], score=float(score), rank=rank + 1, source="vector")
        results.append(doc)

    return results


def _nltk_tokenize(text: str) -> List[str]:
    """
    NLTK 分词：word_tokenize + 小写 + 去停用词。

    为英文文档优化，避免 jieba 把英文术语（如 "Llama", "RLHF"）切碎。
    首次调用会自动下载 punkt / stopwords 资源（~3MB）。
    """
    import nltk
    # 按需下载，已下载时跳过（try/except LookupError 是 NLTK 的标准判断方式）
    for resource in ("tokenizers/punkt_tab", "corpora/stopwords"):
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(resource.split("/")[-1], quiet=True)

    from nltk.corpus import stopwords
    stop_words = set(stopwords.words("english"))

    tokens = nltk.word_tokenize(text.lower())
    # 过滤条件：isalpha() 去除标点和数字；stop_words 去除 "the/is/of" 等无意义高频词
    # 保留有实质语义的词，提高 BM25 的信噪比
    return [t for t in tokens if t.isalpha() and t not in stop_words]


def build_bm25(chunks: List[Dict[str, Any]]) -> BM25Okapi:
    """
    构建 BM25 索引（NLTK word_tokenize + 去停用词，适合英文文档）。

    修复原因：jieba 是中文分词器，会把英文单词按字符切碎，
    例如 "context" → ["c", "on", "text"]，严重损害 BM25 效果。

    Args:
        chunks: chunk 元数据列表。

    Returns:
        BM25Okapi 实例。
    """
    # ── 什么是 BM25 Okapi？ ──
    # BM25（Best Match 25）是经典的关键词检索算法，是 TF-IDF 的改进版。
    # 核心公式：score(D, Q) = Σ IDF(qi) * [tf(qi,D) * (k1+1)] / [tf(qi,D) + k1*(1-b+b*|D|/avgdl)]
    # 其中：
    #   - tf(qi,D)：词 qi 在文档 D 中出现的频率
    #   - IDF(qi)：逆文档频率，越稀有的词 IDF 越高
    #   - k1：词频饱和参数（通常 1.2-2.0），防止高频词得分无限增长
    #   - b：文档长度归一化参数（通常 0.75），短文档中出现一次比长文档更有意义
    #   - |D|/avgdl：文档长度与平均长度之比
    # "Okapi" 是发明此算法的 Okapi BM25 系统的名字。
    # BM25Okapi 默认参数 k1=1.5, b=0.75，适合大多数场景。

    corpus = [_nltk_tokenize(c["text"]) for c in chunks]
    logger.info(f"BM25 索引构建完成（NLTK 分词），语料 {len(corpus)} 条。")
    return BM25Okapi(corpus)


def bm25_search(
    query: str,
    bm25: BM25Okapi,
    chunks: List[Dict[str, Any]],
    top_k: int = 5,
) -> List[Document]:
    """
    纯 BM25 关键词检索。

    Args:
        query:  查询文本。
        bm25:   build_bm25() 返回的实例。
        chunks: chunk 元数据列表。
        top_k:  返回 top-k 结果。

    Returns:
        List[Document]，metadata 含 page、chunk_id、score、rank、source。
    """
    # 查询也必须用同样的分词方式处理，保证词语形式一致
    tokens = _nltk_tokenize(query)
    scores = bm25.get_scores(tokens)   # 返回长度为 N 的数组，每个元素是该 chunk 的 BM25 分数
    # argsort 返回从小到大的索引，[::-1] 翻转为从大到小，[:top_k] 取前 k 个
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for rank, idx in enumerate(top_indices):
        doc = _to_document(chunks[idx], score=float(scores[idx]), rank=rank + 1, source="bm25")
        results.append(doc)

    return results


def rrf_fusion(
    vector_results: List[Dict[str, Any]],
    bm25_results: List[Dict[str, Any]],
    k: int = 60,
    top_k: int = 5,
) -> List[Document]:
    """
    Reciprocal Rank Fusion（RRF）融合两路检索结果。

    RRF 公式：score(d) = Σ 1 / (k + rank_i(d))
    k=60 是经验最优值，平衡高排名文档的影响力。

    Args:
        vector_results: 向量检索结果（含 rank 字段）。
        bm25_results:   BM25 检索结果（含 rank 字段）。
        k:              RRF 平滑参数，默认 60。
        top_k:          融合后返回 top-k。

    Returns:
        融合后的检索结果列表（按 rrf_score 降序）。
    """
    # ── 什么是 RRF？为什么 k=60？ ──
    # RRF（Reciprocal Rank Fusion）是一种无参数的排名融合算法（2009 年由 Cormack 等提出）。
    # 思想：不关心原始分数的绝对值（向量分数和 BM25 分数量纲不同，无法直接相加），
    #       只关心排名。排名越高的文档，其倒数排名越大，得分贡献越多。
    #
    # 例：一个文档在向量检索排第2，在BM25排第1：
    #   RRF = 1/(60+2) + 1/(60+1) = 0.01613 + 0.01639 = 0.03252
    #
    # k=60 的作用："平滑"分母，使得排名靠前的文档之间的分差不要太大，
    # 排名第1和第2的差异从 1/(1+0)=1 vs 1/(1+1)=0.5（比值2:1）
    # 变为 1/(60+1)=0.01639 vs 1/(60+2)=0.01613（比值约1.016:1），
    # 这让后面的多路共识比单路第一名更重要。
    # Cormack 原始论文实验表明 k=60 在多种数据集上效果最好。

    rrf_scores: Dict[str, float] = {}   # chunk_id -> 累积 RRF 分数
    doc_map: Dict[str, Document] = {}   # chunk_id -> Document 对象（用于最终取出）

    for results in [vector_results, bm25_results]:
        for doc in results:
            cid = doc.metadata["chunk_id"]
            # 对每个检索结果，累加其 RRF 贡献分（两路结果都命中的文档会累加两次）
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + doc.metadata["rank"])
            doc_map[cid] = doc   # 保存最新的 doc 对象（两路都有时保存后者，但内容相同）

    sorted_ids = sorted(rrf_scores, key=rrf_scores.__getitem__, reverse=True)[:top_k]
    fused = []
    for rank, cid in enumerate(sorted_ids):
        doc = doc_map[cid]
        # 更新 metadata，覆盖为融合后的字段（source 改为 "rrf"，添加 rrf_score）
        doc.metadata.update(rrf_score=rrf_scores[cid], rank=rank + 1, source="rrf")
        fused.append(doc)

    return fused


def hybrid_search(
    query: str,
    index: faiss.Index,
    chunks: List[Dict[str, Any]],
    bm25: BM25Okapi,
    top_k: int = 5,
    rrf_k: int = 60,
) -> List[Document]:
    """
    混合检索主入口：向量 + BM25 → RRF 融合。

    Args:
        query:  查询文本。
        index:  FAISS 索引。
        chunks: chunk 元数据列表。
        bm25:   BM25Okapi 实例。
        top_k:  最终返回 top-k 结果。
        rrf_k:  RRF 平滑参数。

    Returns:
        融合后的 top-k 检索结果。
    """
    # ── 为什么 candidate_k = top_k * 2？ ──
    # 假设最终只要 top_k=5 个结果，如果两路各只取 5 个候选：
    #   - 向量检索取了 [A,B,C,D,E]，BM25 取了 [F,G,H,I,J]，完全没有重叠
    #   - RRF 只能看到 10 个候选，但真正相关的文档可能在第 6-10 位
    # 取 top_k*2=10 个候选，增加两路的重叠概率，
    # 让同时被两路命中的高质量文档有更大机会进入最终集合
    candidate_k = top_k * 2
    v_results = vector_search(query, index, chunks, top_k=candidate_k)
    b_results = bm25_search(query, bm25, chunks, top_k=candidate_k)
    return rrf_fusion(v_results, b_results, k=rrf_k, top_k=top_k)


def two_stage_retrieve(
    query: str,
    index: faiss.Index,
    bm25: BM25Okapi,
    chunks: List[Dict[str, Any]],
    top_k: int = 5,
    recall_k: int = 30,
    reranker_model: str = "BAAI/bge-reranker-v2-m3",
) -> List[Document]:
    """
    两阶段检索：混合召回 → BGE-Reranker 精排。

    第一阶段（召回）：
      hybrid_search 召回 recall_k=30 条候选，覆盖面广但精度有限。

    第二阶段（精排）：
      CrossEncoder 对每个候选计算 (query, doc) 相关性分数，
      比向量余弦相似度更精准，因为它同时看到了 query 和 doc 的交互。

    模型：BAAI/bge-reranker-v2-m3
      - 多语言，中英文均支持
      - 约500MB，首次运行自动下载到 ~/.cache/huggingface/

    Args:
        query:          查询文本。
        index:          FAISS 索引。
        bm25:           BM25Okapi 实例。
        chunks:         chunk 元数据列表。
        top_k:          精排后最终返回的条数，默认 5。
        recall_k:       召回阶段候选条数，默认 30。
        reranker_model: CrossEncoder 模型名称。

    Returns:
        List[Document]，按 reranker_score 降序，metadata 含 reranker_score 字段。
    """
    # ── 为什么要两阶段？ ──
    # Bi-Encoder（向量检索）：把 query 和 doc 分别编码，速度快，但交互信息有限。
    # Cross-Encoder（Reranker）：把 query+doc 拼接后一起输入 BERT，
    #   模型能看到 query 和 doc 之间的每个词的注意力交互，精度高得多。
    # 代价：CrossEncoder 要对每个候选单独推理，O(N) 计算，无法用于大规模初筛。
    # 解决方案：先用快速的 Bi-Encoder 缩小候选到 30 个，再用精确的 CrossEncoder 精排。
    # 这就是工业界标准的"召回+精排"两阶段架构。

    try:
        from sentence_transformers import CrossEncoder
    except ImportError:
        raise ImportError("请安装 sentence-transformers：pip install sentence-transformers")

    # ── 第一阶段：混合检索召回 recall_k 条候选 ──
    # recall_k=30 远大于最终需要的 top_k=5，保证高召回率，
    # 不至于在这一步漏掉真正相关的文档
    candidates = hybrid_search(query, index, chunks, bm25, top_k=recall_k)

    if not candidates:
        return []

    # ── 第二阶段：CrossEncoder 精排 ──
    model = CrossEncoder(reranker_model)

    # CrossEncoder 输入格式：List[(query, doc_text)]
    # 每个 pair 会被 tokenizer 拼接成 "[CLS] query [SEP] doc [SEP]" 送入 BERT
    pairs = [(query, doc.page_content) for doc in candidates]
    scores = model.predict(pairs)   # 返回 shape (recall_k,) 的 numpy 数组

    # 按分数降序排列，取前 top_k
    ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
    results = []
    for rank, (score, doc) in enumerate(ranked[:top_k]):
        doc.metadata.update(reranker_score=float(score), rank=rank + 1, source="reranker")
        results.append(doc)

    logger.info(
        f"两阶段检索完成：召回 {len(candidates)} 条 → 精排保留 {len(results)} 条，"
        f"top1 reranker_score={results[0].metadata['reranker_score']:.4f}"
    )
    return results


def _generate_hypothetical_answer(query: str) -> str:
    """
    用 glm-4-flash 根据问题生成一段"假设答案"。

    HyDE 的核心思想：原始问题和文档块在语义空间里往往不够对齐
    （问题是疑问句，文档是陈述句），用假设答案替代问题做检索，
    能让 query 向量更接近真实文档的分布。

    Args:
        query: 原始用户问题。

    Returns:
        约100字的假设答案字符串。
    """
    client = get_client()
    prompt = (
        f"请根据以下问题，生成一段可能的答案，100字左右，"
        f"即使不确定也要尽量生成合理的内容：{query}"
    )
    response = client.chat.completions.create(
        model="glm-4-flash",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,   # 略高温度，鼓励生成多样的假设内容，覆盖更多语义方向
        max_tokens=200,
    )
    hyp_answer = response.choices[0].message.content.strip()
    logger.info(f"HyDE 假设答案：{hyp_answer[:80]}…")
    return hyp_answer


def hyde_retrieve(
    query: str,
    index: faiss.Index,
    chunks: List[Dict[str, Any]],
    top_k: int = 5,
) -> List[Document]:
    """
    HyDE 检索（Hypothetical Document Embeddings）。

    两步流程：
      1. 让 LLM 根据问题生成一段"假设答案"（不要求准确，只要语义合理）
      2. 用假设答案的 embedding 做向量检索，而非用原始问题

    为什么有效：
      - 原始问题（疑问句）和文档块（陈述句）在 embedding 空间里天然存在分布偏差
      - 假设答案是陈述句，和文档块的句式、语域更接近，向量更对齐
      - 相当于把"问题→答案"的跨域检索变成了"答案→答案"的同域检索

    Args:
        query:  原始用户问题。
        index:  FAISS 索引。
        chunks: chunk 元数据列表。
        top_k:  返回 top-k 结果。

    Returns:
        List[Document]，metadata 含 source="hyde" 和 hypothetical_answer 字段。
    """
    # Step 1：生成假设答案
    # 注意：这里消耗了一次 LLM 调用，增加了延迟和成本，但通常能提升检索质量
    hyp_answer = _generate_hypothetical_answer(query)

    # Step 2：用假设答案做向量检索（而不是 query 本身）
    # 假设答案的语义更接近文档库中的陈述性内容，
    # 即便答案内容不完全正确，向量方向仍然能指向正确的文档区域
    hyp_vec = embed_query(hyp_answer)
    scores, indices = index.search(hyp_vec, top_k)

    results = []
    for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
        if idx == -1:
            continue
        doc = _to_document(
            chunks[idx],
            score=float(score),
            rank=rank + 1,
            source="hyde",
            hypothetical_answer=hyp_answer,   # 把假设答案也存入 metadata，便于调试
        )
        results.append(doc)

    logger.info(f"HyDE 检索完成：返回 {len(results)} 条，top1 score={results[0].metadata['score']:.4f}")
    return results
