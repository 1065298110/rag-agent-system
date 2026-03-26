"""
hierarchical.py — 层级索引检索模块

两层索引结构：
  摘要层（summary layer）：每页 chunks 合并后由 LLM 生成100字摘要，
                           建独立 FAISS 索引，用于快速定位相关章节。
  细粒度层（chunk layer）：原始 chunks，即现有 FAISS 索引，
                           用于在锁定章节后精准取段。

检索流程：
  1. query → 摘要层 FAISS → top-N 相关页（默认 top3）
  2. 过滤原始 chunks，只保留命中页的 chunks
  3. 在候选 chunks 里做向量检索 → top-k（默认 5）

持久化：
  summary_index.faiss / summary_chunks.pkl  （摘要层，本文件负责构建）
  rag_index.faiss / rag_chunks.pkl          （细粒度层，ingestion.py 负责构建）
"""

from __future__ import annotations

import os
import pickle
import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import List, Dict, Any, Tuple

import faiss
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv
from tqdm import tqdm

from src.retrieval import Document, _to_document, embed_query

load_dotenv()
logger = logging.getLogger(__name__)

# 默认持久化路径
SUMMARY_INDEX_PATH  = "data/summary_index.faiss"
SUMMARY_CHUNKS_PATH = "data/summary_chunks.pkl"


# ──────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────

def _get_client() -> OpenAI:
    return OpenAI(
        api_key=os.getenv("ZHIPUAI_API_KEY"),
        base_url="https://open.bigmodel.cn/api/paas/v4/",
    )


def _merge_page_chunks(chunks: List[Dict[str, Any]]) -> Dict[int, str]:
    """
    将同一页的 chunks 文本合并为一段完整文本。

    Args:
        chunks: 原始 chunk 列表（含 page 字段）。

    Returns:
        {page_num: merged_text} 字典，按页码排序。
    """
    # ── 为什么要合并再摘要，而不是直接对每个 chunk 摘要？ ──
    # 摘要层的目的是"定位章节"，粒度是"页"而不是"段落"。
    # 如果对每个 chunk 单独摘要，摘要层向量数 = chunk 数（几百条），
    # 和细粒度层没有区别，失去了层级结构的意义。
    # 合并为页级文本后，摘要层只有"页数"条向量（几十条），
    # 粗检索速度更快，而且摘要能捕捉整页的主题，避免单 chunk 的局部偏见。
    page_texts: Dict[int, List[str]] = defaultdict(list)
    for c in chunks:
        page_texts[c["page"]].append(c["text"])
    # sorted() 确保按页码升序，输出结果稳定可预期
    return {page: " ".join(texts) for page, texts in sorted(page_texts.items())}


def _generate_summary(content: str, client: OpenAI, retry_delay: float = 2.0) -> str:
    """
    调用 glm-4-flash 对页面内容生成100字摘要。

    Args:
        content:     合并后的页面文本（可能很长，LLM 会自动压缩）。
        client:      OpenAI 兼容客户端。
        retry_delay: API 限速时的等待秒数。

    Returns:
        100字左右的摘要字符串。
    """
    # content[:2000]：只截取前2000字符作为摘要输入
    # 原因：页面文本可能很长，但摘要只需要把握主要内容。
    # 超过2000字符通常不会改变页面主题，截断可以减少 token 消耗和 API 延迟。
    prompt = f"请用100字总结以下内容的核心信息：\n\n{content[:2000]}"
    for attempt in range(1, 6):
        try:
            resp = client.chat.completions.create(
                model="glm-4-flash",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,   # 低温度，摘要要准确忠实，不要创意发挥
                max_tokens=200,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            if attempt >= 5:
                logger.error(f"摘要生成失败（连续5次）：{e}")
                return content[:200]   # 兜底：截断原文前200字作为"摘要"
            logger.warning(f"摘要 API 失败（{e}），{retry_delay * attempt}s 后重试…")
            time.sleep(retry_delay * attempt)   # 指数退避，越失败越等越久
    return content[:200]


# ──────────────────────────────────────────────
# 摘要层构建
# ──────────────────────────────────────────────

def build_summary_layer(
    chunks: List[Dict[str, Any]],
    batch_size: int = 50,
    summary_index_path: str = SUMMARY_INDEX_PATH,
    summary_chunks_path: str = SUMMARY_CHUNKS_PATH,
    force_rebuild: bool = False,
) -> Tuple[faiss.Index, List[Dict[str, Any]]]:
    """
    构建摘要层：合并同页 chunks → LLM 摘要 → Embedding → FAISS 索引。

    Args:
        chunks:               细粒度层的原始 chunk 列表。
        batch_size:           Embedding API 每批条数。
        summary_index_path:   摘要 FAISS 索引保存路径。
        summary_chunks_path:  摘要 chunks pickle 保存路径。
        force_rebuild:        是否强制重建（忽略缓存）。

    Returns:
        (summary_index, summary_chunks) 元组。
        summary_chunks 格式：[{"page": int, "text": str（摘要）,
                               "chunk_id": "summary-{page}",
                               "chunk_idx": 0}, ...]
    """
    # 缓存命中，直接加载（与 ingestion.py 的缓存策略相同）
    if (not force_rebuild
            and Path(summary_index_path).exists()
            and Path(summary_chunks_path).exists()):
        logger.info("检测到摘要层缓存，直接加载（传入 force_rebuild=True 可强制重建）。")
        return _load_summary_layer(summary_index_path, summary_chunks_path)

    logger.info("===== 开始构建摘要层 =====")
    client = _get_client()

    # Step 1：按页合并（N个chunk → M页，M << N）
    page_texts = _merge_page_chunks(chunks)
    logger.info(f"共 {len(page_texts)} 页需要生成摘要。")

    # Step 2：逐页生成摘要（这一步最耗时，每页需要一次 LLM API 调用）
    summary_chunks: List[Dict[str, Any]] = []
    for page, text in tqdm(page_texts.items(), desc="生成摘要"):
        summary = _generate_summary(text, client)
        summary_chunks.append({
            "chunk_id":  f"summary-{page}",   # 前缀 "summary-" 区分摘要层和细粒度层的 id
            "text":      summary,
            "page":      page,
            "chunk_idx": 0,                    # 摘要层每页只有一个"chunk"，index 固定为 0
        })

    # Step 3：批量 Embedding（与 ingestion.py 中相同的策略）
    logger.info(f"对 {len(summary_chunks)} 条摘要做 Embedding…")
    all_vecs: List[List[float]] = []
    texts = [c["text"] for c in summary_chunks]
    batches = [texts[i: i + batch_size] for i in range(0, len(texts), batch_size)]

    api_client = _get_client()
    for batch_idx, batch in enumerate(tqdm(batches, desc="摘要 Embedding")):
        for attempt in range(1, 6):
            try:
                resp = api_client.embeddings.create(model="embedding-3", input=batch)
                vecs = [item.embedding for item in sorted(resp.data, key=lambda x: x.index)]
                all_vecs.extend(vecs)
                break
            except Exception as e:
                if attempt >= 5:
                    raise RuntimeError(f"Batch {batch_idx} embedding 失败：{e}")
                time.sleep(2.0 * attempt)   # 指数退避

    embeddings = np.array(all_vecs, dtype=np.float32)

    # Step 4：构建 FAISS 索引（IndexFlatIP，与细粒度层保持一致，使用余弦相似度）
    dim = embeddings.shape[1]
    summary_index = faiss.IndexFlatIP(dim)
    summary_index.add(embeddings)
    logger.info(f"摘要 FAISS 索引构建完成：{summary_index.ntotal} 个向量。")

    # Step 5：持久化（确保目录存在）
    Path(summary_index_path).parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(summary_index, summary_index_path)
    with open(summary_chunks_path, "wb") as f:
        pickle.dump(summary_chunks, f)
    logger.info(f"摘要索引已保存：{summary_index_path} | {summary_chunks_path}")

    logger.info("===== 摘要层构建完成 =====")
    return summary_index, summary_chunks


def _load_summary_layer(
    summary_index_path: str = SUMMARY_INDEX_PATH,
    summary_chunks_path: str = SUMMARY_CHUNKS_PATH,
) -> Tuple[faiss.Index, List[Dict[str, Any]]]:
    """加载已持久化的摘要层索引。"""
    summary_index = faiss.read_index(summary_index_path)
    with open(summary_chunks_path, "rb") as f:
        summary_chunks = pickle.load(f)
    logger.info(f"摘要层加载完成：{summary_index.ntotal} 个摘要向量，{len(summary_chunks)} 页。")
    return summary_index, summary_chunks


# ──────────────────────────────────────────────
# 两阶段层级检索
# ──────────────────────────────────────────────

def hierarchical_retrieve(
    query: str,
    summary_index: faiss.Index,
    summary_chunks: List[Dict[str, Any]],
    chunk_index: faiss.Index,
    chunks: List[Dict[str, Any]],
    top_sections: int = 3,
    top_k: int = 5,
) -> List[Document]:
    """
    层级检索主函数。

    两阶段流程：
      阶段1（粗检索）：在摘要层定位最相关的 top_sections 个页面，
                      缩小搜索空间，过滤掉不相关章节的噪音。
      阶段2（精检索）：在命中页面的原始 chunks 子集里做向量检索，
                      取 top_k 个最相关的细粒度 chunk。

    与纯向量检索的区别：
      纯向量检索在全量 671 个 chunk 里搜索，容易被不相关页面干扰；
      层级检索先用摘要锁定相关页，再在小集合里精排，信噪比更高。

    Args:
        query:          用户查询。
        summary_index:  摘要层 FAISS 索引。
        summary_chunks: 摘要层 chunk 列表（含 page 字段）。
        chunk_index:    细粒度层 FAISS 索引（全量 chunks）。
        chunks:         细粒度层 chunk 列表。
        top_sections:   阶段1召回的页数，默认 3。
        top_k:          最终返回的 chunk 数，默认 5。

    Returns:
        List[Document]，metadata 含 page、source="hierarchical"、
        summary_score（摘要层得分）、chunk_score（细粒度层得分）。
    """
    # ── 阶段1：摘要层粗检索，定位相关页 ──
    # 摘要层只有"页数"条向量（比如100条），搜索极快，
    # 目的是找出哪几页最可能包含答案
    query_vec = embed_query(query)
    summary_scores, summary_indices = summary_index.search(query_vec, top_sections)

    hit_pages = set()
    page_summary_score: Dict[int, float] = {}
    for score, idx in zip(summary_scores[0], summary_indices[0]):
        if idx == -1:
            continue
        page = summary_chunks[idx]["page"]
        hit_pages.add(page)
        page_summary_score[page] = float(score)   # 记录每个命中页的摘要层得分，供调试用

    logger.info(f"层级检索阶段1：命中页面 {sorted(hit_pages)}，摘要得分 {page_summary_score}")

    if not hit_pages:
        # 退化保证：摘要层全部未命中（极少见），退化为全量向量检索
        logger.warning("摘要层未命中任何页面，退化为全量向量检索。")
        from src.retrieval import vector_search
        return vector_search(query, chunk_index, chunks, top_k=top_k)

    # ── 阶段2：在命中页面的 chunks 子集里做向量检索 ──
    # 只保留命中页面的 chunk，大幅缩小搜索空间
    # 例如：全量 671 个 chunk → 命中 3 页 → 约 15-30 个候选 chunk
    candidate_chunks = [c for c in chunks if c["page"] in hit_pages]
    # 同时记录这些 chunk 在全量 chunks 列表中的原始索引，用于从 FAISS 索引中取回向量
    candidate_indices = [i for i, c in enumerate(chunks) if c["page"] in hit_pages]

    logger.info(f"层级检索阶段2：候选 chunk 数 = {len(candidate_chunks)}")

    if not candidate_chunks:
        logger.warning("候选 chunk 为空，退化为全量向量检索。")
        from src.retrieval import vector_search
        return vector_search(query, chunk_index, chunks, top_k=top_k)

    # ── 为什么用 reconstruct 而不是重新 embed？ ──
    # 重新 embed 的问题：需要再次调用 API，增加延迟和费用，
    # 而这些向量其实已经在 chunk_index 里了。
    # IndexFlatIP.reconstruct(i) 直接从 FAISS 索引的内存存储中取出第 i 个向量，
    # 不需要网络请求，O(1) 时间复杂度，是最高效的方式。
    # 限制：只有 IndexFlat* 系列支持 reconstruct（因为它存储原始向量）；
    # IndexIVF、IndexHNSW 等量化索引不支持，因为它们存的是压缩后的近似向量。
    dim = chunk_index.d   # 取索引的向量维度（与 embeddings.shape[1] 相同）
    candidate_vecs = np.array(
        [chunk_index.reconstruct(int(i)) for i in candidate_indices],
        dtype=np.float32,
    )

    # 构建临时子集索引：只包含命中页面的向量
    # 这样 FAISS search 只在候选子集里比较，不需要扫描全量向量
    sub_index = faiss.IndexFlatIP(dim)
    sub_index.add(candidate_vecs)

    # 在子集索引里检索（top_k 不能超过候选数）
    k = min(top_k, len(candidate_chunks))
    sub_scores, sub_indices = sub_index.search(query_vec, k)

    results: List[Document] = []
    for rank, (score, sub_idx) in enumerate(zip(sub_scores[0], sub_indices[0])):
        if sub_idx == -1:
            continue
        # sub_idx 是候选子集里的索引，candidate_chunks[sub_idx] 是对应的原始 chunk
        orig_chunk = candidate_chunks[sub_idx]
        page = orig_chunk["page"]
        doc = _to_document(
            orig_chunk,
            score=float(score),
            rank=rank + 1,
            source="hierarchical",
            chunk_score=float(score),                         # 细粒度层的向量相似度分数
            summary_score=page_summary_score.get(page, 0.0), # 摘要层的相似度分数（用于分析）
        )
        results.append(doc)

    logger.info(
        f"层级检索完成：返回 {len(results)} 条，"
        f"top1 page={results[0].metadata['page']} chunk_score={results[0].metadata['chunk_score']:.4f}"
    )
    return results
