"""
generation.py — 生成模块

职责：
  1. 将检索到的 chunks 拼接为 context
  2. 构造带引用溯源的 prompt，调用 glm-4-flash 生成回答
  3. 解析并返回带页码引用的结构化答案

TODO: 由 week4 任务实现完整逻辑。
"""

from __future__ import annotations

import os
import logging
from typing import AsyncIterator, List, Dict, Any, Optional

from openai import OpenAI, AsyncOpenAI
from dotenv import load_dotenv
from src.retrieval import Document

load_dotenv()
logger = logging.getLogger(__name__)

# ── 单轮问答用（无对话历史） ──
# 这个 prompt 非常严格，禁止 LLM 引入任何外部知识。
# 适用场景：用户只需要基于当前文档的事实性回答，不需要跨轮对话连贯性。
# 低幻觉风险，答案完全锚定在检索到的 context 里。
SYSTEM_PROMPT = """你是一个严谨的文献问答助手。
回答要求：
1. 只根据提供的上下文作答，不得引入上下文以外的任何信息。
2. 回答简洁直接，避免冗余表述。
3. 如果上下文中找不到答案，直接回复"检索内容中未找到相关信息"。"""

# ── 多轮对话用（含历史摘要槽位） ──
# 与 SYSTEM_PROMPT 的区别：
#   - 包含 {chat_history} 占位符，用于注入历史对话摘要
#   - 包含 {context} 占位符，context 嵌在 system prompt 而非 user prompt
#   - 这种设计让 LLM 在回答时能"记住"前几轮对话，实现追问、消歧等多轮能力
# 权衡：把 context 放进 system prompt 会增加每次请求的 token 数，
#       但能让 LLM 更自然地将历史和当前内容结合起来
CHAT_SYSTEM_TEMPLATE = """你是一个文档问答助手，基于提供的文档内容回答问题。
回答要简洁准确，不要引入文档之外的信息。
在回答末尾标注来源页码，格式：[来源：第X页]

历史对话：
{chat_history}

参考内容：
{context}"""

ANSWER_PROMPT_TEMPLATE = """以下是从文档中检索到的相关内容：

{context}

问题：{question}

请根据上述内容简洁地回答问题。不要补充上下文中没有提到的信息。"""


# ──────────────────────────────────────────────
# 对话记忆（轻量实现，不依赖 langchain 版本）
# ──────────────────────────────────────────────

class ConversationMemory:
    """
    多轮对话记忆，使用 LLM 对历史对话做滚动摘要。

    工作方式：
      - 每轮结束后把 (Q, A) 追加到 _turns 列表
      - 当轮数超过 max_raw_turns，调用 LLM 把历史压缩成摘要字符串
      - 摘要字符串 + 最近 N 轮原文拼接成 chat_history 供 prompt 使用

    相比直接堆历史消息：
      - 不会随轮数线性增长 token
      - 保留语义连贯性，LLM 能理解前文脉络
    """

    # ── 为什么需要 ConversationMemory？ ──
    # LLM 本身是无状态的——每次 API 调用都是独立的，不记得上一次说了什么。
    # 要实现多轮对话，必须把历史对话内容手动拼入每次请求的 prompt。
    # 直接拼接历史的问题：聊 100 轮后历史消息本身就有几万 token，
    # 超出模型上下文窗口，且费用线性增长。
    # 解决方案：用 LLM 把"老旧"的历史压缩成一段摘要，只保留语义精华，
    # 同时保留最近几轮的原文（最新对话通常最相关）。

    def __init__(self, max_raw_turns: int = 3, model: str = "glm-4-flash"):
        self._turns: List[Dict[str, str]] = []   # [{"q": ..., "a": ...}, ...]（原文历史）
        self._summary: str = ""                   # 已压缩的历史摘要字符串
        self.max_raw_turns = max_raw_turns         # 保留原文的最大轮数，超出则压缩最早一轮
        self.model = model

    def add(self, question: str, answer: str) -> None:
        """记录一轮对话，必要时触发摘要压缩。"""
        self._turns.append({"q": question, "a": answer})
        if len(self._turns) > self.max_raw_turns:
            # 超过上限，把最早的一轮压缩掉，释放 token 空间
            self._compress()

    def _compress(self) -> None:
        """把最早的一轮压缩进摘要，释放 _turns 空间。"""
        oldest = self._turns.pop(0)   # 弹出最早的一轮（FIFO 队列语义）
        history_text = f"用户：{oldest['q']}\n助手：{oldest['a']}"
        client = OpenAI(
            api_key=os.getenv("ZHIPUAI_API_KEY"),
            base_url="https://open.bigmodel.cn/api/paas/v4/",
        )
        # 如果已有摘要，要求 LLM 把新内容融入已有摘要（累积摘要策略）
        # 而不是生成独立摘要，这样历史摘要始终是一段连贯的内容
        prompt = (
            f"请将以下对话内容总结为一句话，保留关键信息：\n{history_text}"
            + (f"\n\n已有摘要：{self._summary}" if self._summary else "")
        )
        try:
            resp = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,   # 低温度，要求摘要准确、确定，不要创造性发挥
                max_tokens=150,
            )
            self._summary = resp.choices[0].message.content.strip()
            logger.debug(f"对话摘要更新：{self._summary}")
        except Exception as e:
            # 摘要 API 失败时的兜底：用简单拼接代替 LLM 摘要，
            # 保证记忆功能不完全失效（降级而非崩溃）
            logger.warning(f"摘要压缩失败（{e}），保留原文。")
            self._summary += f" | {oldest['q']}→{oldest['a'][:50]}"

    def format_history(self) -> str:
        """返回供 prompt 使用的历史字符串。"""
        if not self._summary and not self._turns:
            return "（无历史对话）"   # 第一轮时占位，让 LLM 知道这是个槽位
        parts = []
        if self._summary:
            parts.append(f"[历史摘要] {self._summary}")  # 压缩的远期历史
        for t in self._turns:
            # 最近 max_raw_turns 轮保留原文，LLM 能看到完整的近期对话
            parts.append(f"用户：{t['q']}\n助手：{t['a']}")
        return "\n\n".join(parts)

    def clear(self) -> None:
        self._turns.clear()
        self._summary = ""


def build_context(docs: List[Document], max_tokens: int = 3000) -> str:
    """
    将检索到的 Document 列表拼接为 LLM 上下文字符串。

    Args:
        docs:       检索结果列表（List[Document]）。
        max_tokens: 上下文最大字符数（粗估），防止超出 LLM 限制。

    Returns:
        格式化的上下文字符串，每段附带页码标注。
    """
    parts = []
    total_len = 0

    for doc in docs:
        # [Page X] 前缀让 LLM 知道每段内容来自哪一页，
        # LLM 被要求在回答中引用来源页码，这行前缀让它能"对上号"
        snippet = f"[Page {doc.metadata['page']}] {doc.page_content}"
        if total_len + len(snippet) > max_tokens:
            # 超过字符上限就截断，防止 prompt 超出模型 token 限制
            # 注意：这是贪心截断，不会分割单个 snippet
            break
        parts.append(snippet)
        total_len += len(snippet)

    # 用分隔线区分不同 chunk，让 LLM 清楚看到段落边界
    return "\n\n---\n\n".join(parts)


def generate_answer(
    question: str,
    docs: List[Document],
    model: str = "glm-4-flash",
    temperature: float = 0.1,
    memory: Optional[ConversationMemory] = None,
) -> Dict[str, Any]:
    """
    基于检索结果生成带引用溯源的回答，可选接入多轮对话记忆。

    Args:
        question:    用户问题。
        docs:        检索到的 Document 列表。
        model:       生成模型，默认 glm-4-flash。
        temperature: 生成温度，低值保证事实准确性。
        memory:      ConversationMemory 实例；为 None 时走单轮无记忆模式。

    Returns:
        {
            "answer":   str,            # 生成的回答（含来源页码行）
            "sources":  List[int],      # 引用的页码列表
            "context":  str,            # 传给 LLM 的上下文
            "docs":     List[Document], # 原始 Document 列表
        }
    """
    # ── 为什么 temperature=0.1？ ──
    # temperature 控制生成的随机性：0.0 = 完全确定性，1.0 = 高度随机。
    # RAG 场景要求"忠实于检索内容"，不需要创造性，所以用接近 0 的温度，
    # 让模型每次给出高置信度的一致回答，减少幻觉风险。

    client = OpenAI(
        api_key=os.getenv("ZHIPUAI_API_KEY"),
        base_url="https://open.bigmodel.cn/api/paas/v4/",
    )

    context = build_context(docs)
    # 去重并排序，得到本次回答引用的所有页码（用集合去重，防止多个 chunk 来自同一页）
    sources = sorted({doc.metadata["page"] for doc in docs})
    source_line = "  \n[来源：" + "、".join(f"第{p}页" for p in sources) + "]"

    # ── 根据是否有 memory 选择不同的 system prompt ──
    # 两种 prompt 策略的区别：
    #   有 memory：context 放在 system 里，方便 LLM 在整个多轮对话中保持对文档的"感知"
    #   无 memory：context 和 question 一起放在 user 消息里，更简单直接
    if memory is not None:
        system_content = CHAT_SYSTEM_TEMPLATE.format(
            chat_history=memory.format_history(),
            context=context,
        )
        # 多轮模式：system 已含 context，user 只发问题（避免 context 重复出现在消息中）
        messages = [
            {"role": "system", "content": system_content},
            {"role": "user",   "content": question},
        ]
    else:
        # 单轮模式：把 context 拼入 user prompt（更直白，LLM 能清楚看到 Q+context 的对应关系）
        prompt = ANSWER_PROMPT_TEMPLATE.format(context=context, question=question)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ]

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
    )

    raw = response.choices[0].message.content
    if not raw or not raw.strip():
        # LLM 偶尔返回空内容（网络问题或内容过滤），用兜底文案替代
        logger.warning(f"LLM 返回空内容！question={question!r}，finish_reason={response.choices[0].finish_reason!r}")
        raw = "检索内容中未找到相关信息"

    answer = raw + source_line   # 把来源页码追加到回答末尾

    # ── 有 memory 时自动记录本轮 ──
    if memory is not None:
        memory.add(question, raw)   # 存原始回答（不含 source_line，避免摘要里夹杂格式噪音）

    return {
        "answer":  answer,
        "sources": sources,
        "context": context,
        "docs":    docs,
    }


async def astream_answer(
    question: str,
    docs: List[Document],
    model: str = "glm-4-flash",
    temperature: float = 0.1,
) -> AsyncIterator[str]:
    """
    流式生成回答，逐 token yield 文本片段，末尾追加来源页码。

    用法示例：
        async for chunk in astream_answer(question, docs):
            print(chunk, end="", flush=True)

    Args:
        question:    用户问题。
        docs:        检索到的 Document 列表。
        model:       生成模型，默认 glm-4-flash。
        temperature: 生成温度。

    Yields:
        str: 每次 yield 一个文本片段，最后 yield 来源行。
    """
    # ── 为什么需要流式接口？ ──
    # glm-4-flash 生成一个完整回答可能需要 3-10 秒，
    # 非流式接口在这段时间内前端完全没有反馈，用户体验差。
    # 流式接口让 LLM 一边生成一边把内容推送给前端，
    # 用户看到"打字"效果，感知延迟从"等待完成"变成"立即开始"。
    # AsyncOpenAI + stream=True 实现了服务器发送事件（SSE）风格的流式传输。

    client = AsyncOpenAI(
        api_key=os.getenv("ZHIPUAI_API_KEY"),
        base_url="https://open.bigmodel.cn/api/paas/v4/",
    )

    context = build_context(docs)
    prompt = ANSWER_PROMPT_TEMPLATE.format(context=context, question=question)
    sources = sorted({doc.metadata["page"] for doc in docs})

    # stream=True：让 API 以 Server-Sent Events 格式逐 token 推送，而非等生成完毕才返回
    stream = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        stream=True,
    )

    async for chunk in stream:
        delta = chunk.choices[0].delta.content   # 每个 chunk 只包含新增的一小段文本
        if delta:
            yield delta   # 立即推送给调用方（前端），实现实时显示效果

    # 流结束后追加来源行
    # 注意：这行在全部正文生成完毕后才追加，前端需要特殊处理（见 server.py 的 |||SOURCES:|| 机制）
    source_line = "\n[来源：" + "、".join(f"第{p}页" for p in sources) + "]"
    yield source_line
