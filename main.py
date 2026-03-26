"""
main.py — RAG 系统主入口

用法示例：
  # 1. 构建索引
  python main.py ingest --pdf data/llama2.pdf

  # 2. 单条查询（混合检索）
  python main.py query --q "What are the key safety features of Llama 2?"

  # 3. 单条查询（指定策略）
  python main.py query --q "..." --strategy vector
  python main.py query --q "..." --strategy bm25
  python main.py query --q "..." --strategy hybrid

  # 4. 运行 RAGAS 评估
  python main.py evaluate --test tests/test_set.json
"""

import argparse
import logging
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# 默认路径
INDEX_PATH  = "data/rag_index.faiss"
CHUNKS_PATH = "data/rag_chunks.pkl"


def cmd_ingest(args: argparse.Namespace) -> None:
    """执行文档摄入，构建/重建 FAISS 索引。"""
    from src.ingestion import ingest

    index, chunks = ingest(
        pdf_path=args.pdf,
        index_path=INDEX_PATH,
        chunks_path=CHUNKS_PATH,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        batch_size=args.batch_size,
        force_rebuild=args.force,
    )
    print(f"\n✓ 摄入完成：{len(chunks)} 个 chunk，FAISS 向量数 {index.ntotal}")


def _load_hierarchical(chunks):
    """加载或构建摘要层索引（供 query 和 evaluate 共用）。"""
    from src.hierarchical import build_summary_layer
    return build_summary_layer(chunks)


def cmd_query(args: argparse.Namespace) -> None:
    """执行单条查询并打印结果。"""
    from src.ingestion import load_index
    from src.retrieval import vector_search, bm25_search, hybrid_search, build_bm25, two_stage_retrieve, hyde_retrieve
    from src.generation import generate_answer

    index, chunks = load_index(INDEX_PATH, CHUNKS_PATH)
    bm25 = build_bm25(chunks)

    strategy = args.strategy
    top_k = args.top_k

    if strategy == "vector":
        results = vector_search(args.q, index, chunks, top_k=top_k)
    elif strategy == "bm25":
        results = bm25_search(args.q, bm25, chunks, top_k=top_k)
    elif strategy == "reranker":
        results = two_stage_retrieve(args.q, index, bm25, chunks, top_k=top_k)
    elif strategy == "hyde":
        results = hyde_retrieve(args.q, index, chunks, top_k=top_k)
    elif strategy == "hierarchical":
        from src.hierarchical import hierarchical_retrieve
        summary_index, summary_chunks = _load_hierarchical(chunks)
        results = hierarchical_retrieve(args.q, summary_index, summary_chunks, index, chunks, top_k=top_k)
    else:  # hybrid（默认）
        results = hybrid_search(args.q, index, chunks, bm25, top_k=top_k)

    print(f"\n=== 检索结果 [{strategy}，top {top_k}] ===")
    for r in results:
        score_key = "rrf_score" if strategy == "hybrid" else "score"
        print(f"  [{r.metadata['rank']}] Page {r.metadata['page']} | score={r.metadata.get(score_key, 0):.4f}")
        print(f"       {r.page_content[:120]}…\n")

    print("=== 生成回答 ===")
    output = generate_answer(args.q, results)
    print(output["answer"])
    print(f"\n来源页码：{output['sources']}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    """运行 RAGAS 评估 pipeline。"""
    from src.ingestion import load_index
    from src.retrieval import vector_search, bm25_search, hybrid_search, build_bm25, two_stage_retrieve, hyde_retrieve
    from src.evaluation import run_ragas_evaluation

    index, chunks = load_index(INDEX_PATH, CHUNKS_PATH)
    bm25 = build_bm25(chunks)

    # 根据 --strategy 选择检索函数
    strategy = args.strategy
    top_k = args.top_k
    if strategy == "vector":
        retrieval_func = lambda q: vector_search(q, index, chunks, top_k=top_k)
    elif strategy == "bm25":
        retrieval_func = lambda q: bm25_search(q, bm25, chunks, top_k=top_k)
    elif strategy == "reranker":
        retrieval_func = lambda q: two_stage_retrieve(q, index, bm25, chunks, top_k=top_k)
    elif strategy == "hyde":
        retrieval_func = lambda q: hyde_retrieve(q, index, chunks, top_k=top_k)
    elif strategy == "hierarchical":
        from src.hierarchical import hierarchical_retrieve
        summary_index, summary_chunks = _load_hierarchical(chunks)
        retrieval_func = lambda q: hierarchical_retrieve(q, summary_index, summary_chunks, index, chunks, top_k=top_k)
    else:
        retrieval_func = lambda q: hybrid_search(q, index, chunks, bm25, top_k=top_k)

    config = {"策略": strategy, "top_k": top_k, "测试集": args.test}
    scores = run_ragas_evaluation(
        retrieval_func=retrieval_func,
        config=config,
        test_set_path=args.test,
    )

    print("\n===== RAGAS 评估结果 =====")
    for metric, score in scores.items():
        print(f"  {metric:<25} {score:.4f}")
    print(f"\n结果已写入：experiments/results.md")


def cmd_chat(args: argparse.Namespace) -> None:
    """交互式多轮对话模式，支持连续追问，输入 exit 退出。"""
    from src.ingestion import load_index
    from src.retrieval import vector_search, bm25_search, hybrid_search, build_bm25, two_stage_retrieve, hyde_retrieve
    from src.generation import generate_answer, ConversationMemory

    index, chunks = load_index(INDEX_PATH, CHUNKS_PATH)
    bm25 = build_bm25(chunks)

    strategy = args.strategy
    top_k = args.top_k

    # 构建检索函数
    if strategy == "vector":
        retrieve = lambda q: vector_search(q, index, chunks, top_k=top_k)
    elif strategy == "bm25":
        retrieve = lambda q: bm25_search(q, bm25, chunks, top_k=top_k)
    elif strategy == "reranker":
        retrieve = lambda q: two_stage_retrieve(q, index, bm25, chunks, top_k=top_k)
    elif strategy == "hyde":
        retrieve = lambda q: hyde_retrieve(q, index, chunks, top_k=top_k)
    elif strategy == "hierarchical":
        from src.hierarchical import hierarchical_retrieve
        summary_index, summary_chunks = _load_hierarchical(chunks)
        retrieve = lambda q: hierarchical_retrieve(q, summary_index, summary_chunks, index, chunks, top_k=top_k)
    else:
        retrieve = lambda q: hybrid_search(q, index, chunks, bm25, top_k=top_k)

    memory = ConversationMemory(max_raw_turns=3)

    print(f"\n{'='*60}")
    print(f"  RAG 多轮对话模式  |  策略：{strategy}  |  top_k={top_k}")
    print(f"  输入问题后按回车，输入 exit 退出，输入 clear 清空记忆")
    print(f"{'='*60}\n")

    turn = 0
    while True:
        try:
            question = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n退出对话。")
            break

        if not question:
            continue
        if question.lower() == "exit":
            print("再见！")
            break
        if question.lower() == "clear":
            memory.clear()
            print("[记忆已清空]\n")
            continue

        turn += 1
        print(f"\n[检索中…]", end=" ", flush=True)
        docs = retrieve(question)
        sources = sorted({doc.metadata["page"] for doc in docs})
        print(f"命中页码：{sources}")

        output = generate_answer(question, docs, memory=memory)

        print(f"\nAssistant > {output['answer']}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="多策略 RAG 系统（智谱 + FAISS + BM25 + RRF）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # ── ingest ──
    p_ingest = sub.add_parser("ingest", help="构建文档索引")
    p_ingest.add_argument("--pdf", required=True, help="PDF 文件路径")
    p_ingest.add_argument("--chunk-size", type=int, default=512)
    p_ingest.add_argument("--chunk-overlap", type=int, default=50)
    p_ingest.add_argument("--batch-size", type=int, default=50)
    p_ingest.add_argument("--force", action="store_true", help="强制重建索引")

    # ── query ──
    p_query = sub.add_parser("query", help="查询并生成回答")
    p_query.add_argument("--q", required=True, help="查询问题")
    p_query.add_argument("--strategy", choices=["vector", "bm25", "hybrid", "reranker", "hyde", "hierarchical"], default="hybrid")
    p_query.add_argument("--top-k", type=int, default=5)

    # ── evaluate ──
    p_eval = sub.add_parser("evaluate", help="RAGAS 评估")
    p_eval.add_argument("--test", default="tests/test_set.json", help="测试集路径")
    p_eval.add_argument("--strategy", choices=["vector", "bm25", "hybrid", "reranker", "hyde", "hierarchical"], default="hybrid")
    p_eval.add_argument("--top-k", type=int, default=5)

    # ── chat ──
    p_chat = sub.add_parser("chat", help="交互式多轮对话")
    p_chat.add_argument("--strategy", choices=["vector", "bm25", "hybrid", "reranker", "hyde", "hierarchical"], default="reranker")
    p_chat.add_argument("--top-k", type=int, default=5)

    args = parser.parse_args()
    {
        "ingest":   cmd_ingest,
        "query":    cmd_query,
        "evaluate": cmd_evaluate,
        "chat":     cmd_chat,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
