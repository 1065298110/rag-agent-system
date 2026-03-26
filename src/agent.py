"""
agent.py — 多工具 ReAct Agent（基于 LangGraph 1.x）

LangChain 1.x 已将 AgentExecutor 迁移到 LangGraph，
langgraph.prebuilt.create_react_agent 是官方推荐的 ReAct Agent 构建方式。

三类工具：
  1. rag_search  ：混合检索已上传文档 + LLM 生成（优先使用）
  2. web_search  ：DuckDuckGo 搜索实时信息（文档无法覆盖时使用）
  3. calculator  ：安全计算数学表达式

推理框架：LangGraph ReAct
  Agent 是一个状态机（StateGraph），节点之间用消息传递：
    user message → AI（思考+工具调用）→ Tool → AI（观察+继续）→ ... → 最终回答
  这是 LangChain 1.x 的标准 Agent 实现，取代了旧版 AgentExecutor。
"""

from __future__ import annotations

import ast
import logging
import os
import re
from typing import Any, Dict, List

from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# 安全计算器
# ──────────────────────────────────────────────

def _safe_eval(expression: str) -> str:
    """
    白名单 AST 验证后计算数学表达式，防止代码注入。
    只允许数字字面量和基本四则运算节点。
    """
    ALLOWED = (
        ast.Expression, ast.BinOp, ast.UnaryOp,
        ast.Num, ast.Constant,
        ast.Add, ast.Sub, ast.Mult, ast.Div,
        ast.Mod, ast.Pow, ast.FloorDiv,
        ast.UAdd, ast.USub,
    )
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as e:
        return f"表达式语法错误：{e}"
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED):
            return f"不允许的操作：{type(node).__name__}。只支持基本数学运算（+、-、*、/、**、//、%）"
    try:
        return str(eval(compile(tree, "<string>", "eval")))  # noqa: S307
    except ZeroDivisionError:
        return "计算错误：除数不能为零"
    except Exception as e:
        return f"计算错误：{e}"


# ──────────────────────────────────────────────
# Agent 工厂函数
# ──────────────────────────────────────────────

def create_agent(index, chunks, bm25, include_rag_tool: bool = False):
    """
    工厂函数：构建 LangGraph Agent。

    Args:
        include_rag_tool: 是否把 rag_search 暴露给 Agent 调用。
            True  → Agent 自行决定是否调 rag_search（LLM 决策，容易偷懒）
            False → rag_search 由调用方（server.py）预执行，Agent 只有
                    web_search + calculator，决策更简单可靠（默认）

    Returns:
        LangGraph CompiledStateGraph
    """
    from langchain_core.tools import tool
    from langchain_openai import ChatOpenAI
    # LangChain 1.x 正式 API：langchain.agents.create_agent
    # 参数 system_prompt（而非旧版的 prompt）传入角色指令
    from langchain.agents import create_agent

    # ── Tool 1: rag_search（闭包绑定 RAG 状态）──
    @tool
    def rag_search(query: str) -> str:
        """搜索已上传的文档内容，回答关于文档的问题。当问题与已上传的PDF文档内容相关时使用此工具。"""
        try:
            from src.retrieval import hybrid_search
            from src.generation import build_context
            from openai import OpenAI

            docs = hybrid_search(query, index, chunks, bm25, top_k=5)
            if not docs:
                return "文档中未找到与该问题相关的内容。"

            context = build_context(docs)
            sources = sorted({doc.metadata["page"] for doc in docs})

            client = OpenAI(
                api_key=os.getenv("ZHIPUAI_API_KEY"),
                base_url="https://open.bigmodel.cn/api/paas/v4/",
            )
            resp = client.chat.completions.create(
                model="glm-4-flash",
                messages=[
                    {"role": "system", "content": "你是文档问答助手，只根据提供的内容作答，不引入额外知识。"},
                    {"role": "user",   "content": f"参考内容：\n{context}\n\n问题：{query}"},
                ],
                temperature=0.1,
            )
            answer = resp.choices[0].message.content.strip()
            source_str = "、".join(f"第{p}页" for p in sources)
            return f"{answer}\n[来源：{source_str}]"
        except Exception as e:
            logger.exception("rag_search 执行失败")
            return f"文档检索失败：{e}"

    # ── Tool 2: web_search ──
    @tool
    def web_search(query: str) -> str:
        """搜索互联网获取实时信息。当问题需要最新数据、当前事件或文档中没有的信息时使用此工具。"""
        try:
            from langchain_community.tools import DuckDuckGoSearchRun
            result = DuckDuckGoSearchRun().run(query)
            return result if result else "未找到相关搜索结果。"
        except Exception as e:
            logger.warning(f"web_search 失败：{e}")
            return f"网络搜索失败：{e}"

    # ── Tool 3: calculator ──
    @tool
    def calculator(expression: str) -> str:
        """计算数学表达式。当问题涉及数值计算时使用此工具。输入标准数学表达式如 '2+2' 或 '100*0.8'"""
        return _safe_eval(expression)

    # ── LLM：智谱 glm-4-flash（OpenAI 兼容接口）──
    # ChatOpenAI 通过 base_url 参数适配任何 OpenAI 兼容 API
    llm = ChatOpenAI(
        model="glm-4-flash",
        api_key=os.getenv("ZHIPUAI_API_KEY"),
        base_url="https://open.bigmodel.cn/api/paas/v4/",
        temperature=0.1,
    )

    # ── 工具列表和 system_prompt 根据 include_rag_tool 分两种模式 ──
    #
    # 默认模式（include_rag_tool=False）：
    #   rag_search 由 server.py 预执行并注入消息，Agent 只暴露 web_search + calculator。
    #   优点：LLM 不会重复调 rag_search，决策空间小（只需判断是否补充 web / 计算），
    #         "现在最流行"这类问题文档上下文明显不够，LLM 更容易决定调 web_search。
    #
    # 完整模式（include_rag_tool=True）：
    #   三个工具全部暴露，LLM 自行决定先调哪个（用于测试或无预检索场景）。
    if include_rag_tool:
        tools_list = [rag_search, web_search, calculator]
        SYSTEM_PROMPT = (
            "你是一个智能文档助手。"
            "有文档相关问题时先调 rag_search，实时信息用 web_search，计算用 calculator。"
        )
    else:
        # 不暴露 rag_search，文档上下文已由调用方注入 user message
        tools_list = [web_search, calculator]
        SYSTEM_PROMPT = (
            "你是一个智能文档助手。用户消息中已包含文档检索结果。\n"
            "规则：\n"
            "1. 优先基于消息中的文档内容回答。\n"
            "2. 如果文档内容提及2022年份之后的问题，信息明显不足（如问到实时信息、最新动态、当前年份的新模型等），"
            "使用 web_search 补充。\n"
            "3. 需要数值计算时使用 calculator。\n"
            "4. 不要重复调用已有文档上下文相关的检索。"
        )

    agent = create_agent(
        model=llm,
        tools=tools_list,
        system_prompt=SYSTEM_PROMPT,
    )
    return agent


# ──────────────────────────────────────────────
# 执行 Agent 并格式化结果
# ──────────────────────────────────────────────

def run_agent(
    agent,
    question: str,
    rag_context: str = "",
    rag_sources: List[int] = None,
) -> Dict[str, Any]:
    """
    调用 LangGraph Agent 并整理为前端可用的结构化结果。

    设计说明：
      rag_context 由调用方（server.py）在调用前通过 hybrid_search 预先获取，
      注入到 Agent 的初始消息里，保证文档内容一定被看到。
      Agent 只需决定是否还需要 web_search 或 calculator 作为补充。

    LangGraph 返回的消息列表结构：
      HumanMessage  → 用户输入（含预检索的文档上下文）
      AIMessage     → AI 推理（含 tool_calls 字段）
      ToolMessage   → 工具返回结果
      AIMessage     → 最终回答（无 tool_calls）

    Args:
        agent:       create_agent() 返回的 CompiledStateGraph
        question:    用户问题
        rag_context: 预先检索好的文档上下文（由 server.py 传入）
        rag_sources: 来源页码列表

    Returns:
        {"answer": str, "tools_used": List[str], "thought_process": str}
    """
    if rag_sources is None:
        rag_sources = []

    # ── 构建注入了文档上下文的初始消息 ──
    # 把预检索结果直接放进 user message，让 LLM 能看到文档内容，
    # 不再依赖它自己决定是否调用 rag_search（避免 function calling 不稳定的问题）。
    if rag_context:
        src_hint = ("、".join(f"第{p}页" for p in rag_sources)) if rag_sources else "未知页"
        user_content = (
            f"问题：{question}\n\n"
            f"[已检索文档，相关内容如下（来源：{src_hint}）]\n"
            f"{rag_context}\n\n"
            "请基于以上文档内容回答问题。"
            "如果文档内容不足以回答，可以使用 web_search 补充。"
            "如果需要数值计算，使用 calculator。"
        )
    else:
        user_content = (
            f"问题：{question}\n\n"
            "[已检索文档，未找到相关内容，请使用 web_search 搜索互联网获取答案。]"
        )

    try:
        result = agent.invoke({"messages": [{"role": "user", "content": user_content}]})
    except Exception as e:
        logger.exception("Agent 执行失败")
        return {
            "answer":          f"Agent 执行出错：{e}",
            "tools_used":      [],
            "thought_process": f"执行异常：{e}",
        }

    messages = result.get("messages", [])

    # ── 提取最终回答 ──
    # 最后一条无 tool_calls 的 AIMessage 就是最终回答
    answer = ""
    for msg in reversed(messages):
        if hasattr(msg, "content") and msg.__class__.__name__ == "AIMessage":
            if not getattr(msg, "tool_calls", None):
                answer = msg.content
                break
    if not answer:
        answer = "Agent 未能生成回答"

    # ── 提取工具使用情况 ──
    # AIMessage.tool_calls 是 [{"name": ..., "args": ..., "id": ...}] 格式
    seen: set = set()
    tools_used: List[str] = []
    thought_parts: List[str] = []
    step_num = 0

    for msg in messages:
        cls = msg.__class__.__name__
        if cls == "AIMessage" and getattr(msg, "tool_calls", None):
            # 这条 AI 消息包含工具调用请求
            # ── 清理 glm-4-flash 的 JSON 噪音 ──
            # glm-4-flash 有时会把原始 streaming delta JSON 混入 content 字段，
            # 形如 "正常思考文字{"index":0,"finish_reason":"tool_calls",...}"
            # 用正则把第一个 { 及其后的 JSON 内容截掉，只保留前面的自然语言部分。
            raw_thought = msg.content or ""
            clean_thought = re.sub(r'\{.*$', '', raw_thought, flags=re.DOTALL).strip()
            thought_text = clean_thought or "（调用工具）"

            for tc in msg.tool_calls:
                tool_name  = tc.get("name", "")
                tool_input = tc.get("args", {})
                if tool_name and tool_name not in seen:
                    seen.add(tool_name)
                    tools_used.append(tool_name)
                step_num += 1
                thought_parts.append(
                    f"[步骤 {step_num}]\n"
                    f"思考：{thought_text}\n"
                    f"工具：{tool_name}  输入：{tool_input}"
                )
        elif cls == "ToolMessage":
            # 工具返回的观测结果
            obs = str(msg.content)[:300]
            obs_preview = obs + ("…" if len(str(msg.content)) > 300 else "")
            if thought_parts:
                thought_parts[-1] += f"\n结果：{obs_preview}"

    thought_process = (
        "\n\n".join(thought_parts)
        if thought_parts
        else "无需工具调用，直接回答。"
    )

    # rag_search 在 endpoint 里预先调用，不会出现在 Agent 消息链里，
    # 手动加入 tools_used 确保前端显示正确
    if rag_context and "rag_search" not in tools_used:
        tools_used.insert(0, "rag_search")

    # 在 thought_process 开头补充 rag_search 步骤
    if rag_context:
        src_hint = ("、".join(f"第{p}页" for p in rag_sources)) if rag_sources else "未知页"
        rag_step = (
            f"[步骤 0 · 预检索]\n"
            f"思考：强制先检索文档，保证文档内容优先\n"
            f"工具：rag_search  输入：{question!r}\n"
            f"结果：检索到 {len(rag_sources)} 页相关内容（{src_hint}）"
        )
        thought_process = rag_step + ("\n\n" + thought_process if thought_parts else "")

    return {
        "answer":          answer,
        "tools_used":      tools_used,
        "thought_process": thought_process,
    }
