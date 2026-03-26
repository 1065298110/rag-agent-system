"""
evaluation.py — RAGAS 评估模块

评估四项核心指标：
  - faithfulness:       回答是否忠实于检索到的上下文
  - answer_relevancy:   回答与问题的相关性
  - context_precision:  检索上下文的精确率
  - context_recall:     检索上下文的召回率
"""

from __future__ import annotations

import os
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Dict, Any

from dotenv import load_dotenv

from src.retrieval import Document
from src.generation import generate_answer

load_dotenv()
logger = logging.getLogger(__name__)

RESULTS_PATH = "experiments/results.md"


# ──────────────────────────────────────────────
# 测试集加载
# ──────────────────────────────────────────────

def load_test_set(path: str = "tests/test_set.json") -> List[Dict[str, Any]]:
    """
    加载测试集 JSON 文件。

    Args:
        path: 测试集文件路径，格式 [{"question": "...", "answer": "..."}, ...]

    Returns:
        测试样本列表。
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ──────────────────────────────────────────────
# RAGAS 评估核心
# ──────────────────────────────────────────────

def run_ragas_evaluation(
    retrieval_func: Callable[[str], List[Document]],
    config: Dict[str, Any] | None = None,
    test_set_path: str = "tests/test_set.json",
    results_path: str = RESULTS_PATH,
) -> Dict[str, float]:
    """
    完整 RAGAS 评估 pipeline：加载测试集 → 检索 → 生成 → 评估 → 写入 results.md。

    Args:
        retrieval_func: 接收 question(str)，返回 List[Document] 的检索函数。
                        方便在 vector / bm25 / hybrid 之间切换，例如：
                            retrieval_func = lambda q: hybrid_search(q, index, chunks, bm25)
        config:         本次实验配置说明，写入 results.md，例如：
                            {"策略": "hybrid", "top_k": 5, "rrf_k": 60}
        test_set_path:  测试集路径。
        results_path:   实验结果写入路径。

    Returns:
        各指标平均分字典：
        {"faithfulness": 0.85, "answer_relevancy": 0.90, ...}
    """
    try:
        from ragas import evaluate
        from ragas.metrics import (
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        )
        from datasets import Dataset
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    except ImportError:
        raise ImportError("请安装依赖：pip install ragas datasets langchain-openai")

    # ── 1. 加载测试集 ──
    test_set = load_test_set(test_set_path)
    logger.info(f"加载测试集：{len(test_set)} 条样本。")

    # ── 2. 逐条检索 + 生成 ──
    questions, answers, contexts, ground_truths = [], [], [], []

    for i, item in enumerate(test_set):
        q = item["question"]
        logger.info(f"[{i+1}/{len(test_set)}] 处理：{q[:60]}…")

        docs = retrieval_func(q)
        output = generate_answer(q, docs)

        answer = output["answer"]
        ctx    = [doc.page_content for doc in docs]

        # ── 排查：打印每条数据详情 ──
        print(f"\n{'='*60}")
        print(f"[样本 {i+1}] question : {q}")
        print(f"[样本 {i+1}] answer   : {repr(answer[:200]) if answer else '<<EMPTY>>'}")
        print(f"[样本 {i+1}] contexts : {len(ctx)} 段，首段前80字：{ctx[0][:80] if ctx else '<<NO CONTEXT>>'}")

        # ── 空答案检测 ──
        if not answer or not answer.strip():
            logger.warning(f"[样本 {i+1}] answer 为空！question={q!r}")

        questions.append(q)
        answers.append(answer)
        contexts.append(ctx)
        ground_truths.append(item["answer"])

    # ── 2.5 汇总空答案统计 ──
    empty_indices = [i+1 for i, a in enumerate(answers) if not a or not a.strip()]
    if empty_indices:
        logger.warning(f"共 {len(empty_indices)} 条空答案，样本编号：{empty_indices}")
        logger.warning("answer_relevancy 出现 nan 很可能由这些空答案引起。")
    else:
        logger.info("所有答案非空，nan 可能来自 RAGAS 内部评估失败（LLM 返回格式异常）。")

    # ── 3. 构建 RAGAS Dataset ──
    dataset = Dataset.from_dict({
        "question":     questions,
        "answer":       answers,
        "contexts":     contexts,
        "ground_truth": ground_truths,
    })

    # ── 4. 配置智谱 LLM / Embeddings 作为 RAGAS 评估器 ──
    api_key  = os.getenv("ZHIPUAI_API_KEY")
    base_url = "https://open.bigmodel.cn/api/paas/v4/"

    llm = ChatOpenAI(
        model="glm-4-flash",
        openai_api_key=api_key,
        openai_api_base=base_url,
        temperature=0,
    )
    embeddings = OpenAIEmbeddings(
        model="embedding-3",
        openai_api_key=api_key,
        openai_api_base=base_url,
    )

    # ── 5. 运行评估 ──
    result = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=llm,
        embeddings=embeddings,
    )

    def _mean(v) -> float:
        """兼容新版 RAGAS 返回列表和旧版返回标量两种情况。"""
        if isinstance(v, (list, tuple)):
            valid = [x for x in v if x is not None]
            return float(sum(valid) / len(valid)) if valid else 0.0
        return float(v)

    scores = {
        "faithfulness":      _mean(result["faithfulness"]),
        "answer_relevancy":  _mean(result["answer_relevancy"]),
        "context_precision": _mean(result["context_precision"]),
        "context_recall":    _mean(result["context_recall"]),
    }
    logger.info("RAGAS 评估完成：" + str(scores))

    # ── 6. 写入 results.md ──
    _append_results(scores, config or {}, results_path)

    return scores


# ──────────────────────────────────────────────
# 结果写入
# ──────────────────────────────────────────────

def _append_results(
    scores: Dict[str, float],
    config: Dict[str, Any],
    results_path: str,
) -> None:
    """
    将评估结果以 Markdown 表格形式追加写入 results.md。

    每次写入包含：
      - 时间戳
      - 配置说明（key-value 表格）
      - 四项指标得分表格

    Args:
        scores:       RAGAS 指标得分字典。
        config:       本次实验配置字典。
        results_path: 写入文件路径。
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 配置行
    config_rows = "\n".join(
        f"| {k} | {v} |" for k, v in config.items()
    ) if config else "| （无） | — |"

    block = f"""
---

### 评估记录 · {timestamp}

**配置说明**

| 参数 | 值 |
|------|----|
{config_rows}

**RAGAS 指标**

| 指标 | 得分 |
|------|------|
| faithfulness | {scores['faithfulness']:.4f} |
| answer_relevancy | {scores['answer_relevancy']:.4f} |
| context_precision | {scores['context_precision']:.4f} |
| context_recall | {scores['context_recall']:.4f} |
"""

    Path(results_path).parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "a", encoding="utf-8") as f:
        f.write(block)

    logger.info(f"结果已追加写入：{results_path}")
