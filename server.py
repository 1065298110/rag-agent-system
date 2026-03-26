"""
server.py — Multi-Strategy RAG FastAPI 后端

启动：uvicorn server:app --reload --port 8000
"""

from __future__ import annotations

import os
import sys
import asyncio
import tempfile
import logging
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from openai import AsyncOpenAI
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(__file__))
load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# App
# ─────────────────────────────────────────────
app = FastAPI(title="Multi-Strategy RAG", version="1.0")

# CORS 中间件：允许任何来源访问（开发阶段方便调试）
# 生产环境应把 allow_origins 改为具体的前端域名，防止跨站请求伪造
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

os.makedirs("static", exist_ok=True)
# 挂载静态文件目录：所有 /static/* 请求直接返回 static/ 目录下的文件（CSS、JS、图片等）
app.mount("/static", StaticFiles(directory="static"), name="static")


# ─────────────────────────────────────────────
# 全局状态
# ─────────────────────────────────────────────
# ── 为什么用全局字典而不是类实例？ ──
# FastAPI 是单进程多协程模型，同一个进程内的所有请求共享同一个内存空间。
# 用模块级全局字典存索引，所有请求都能访问到已加载的 FAISS 索引和 BM25，
# 避免每次请求都重新加载索引（加载一次 faiss 文件约需几秒）。
rag: dict = {
    "index":          None,   # faiss.Index：细粒度层向量索引
    "chunks":         None,   # List[Dict]：对应 chunk 元数据
    "bm25":           None,   # BM25Okapi：关键词索引
    "summary_index":  None,   # faiss.Index（摘要层），仅 hierarchical 策略使用
    "summary_chunks": None,   # List[Dict]（摘要层）
}
# 每种检索策略独立维护一套对话记忆，
# 这样用户切换策略时，各策略的多轮对话上下文互不干扰
memories: dict = {}   # strategy -> ConversationMemory


# ─────────────────────────────────────────────
# 请求模型
# ─────────────────────────────────────────────
class QueryRequest(BaseModel):
    question: str
    strategy: str = "hybrid"   # 默认使用混合检索策略
    top_k: int = 5

class AgentQueryRequest(BaseModel):
    question: str


# ─────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────
def _require_index():
    """检查索引是否已加载，未加载时抛出 400 错误（前端显示友好提示）。"""
    if rag["index"] is None:
        raise HTTPException(status_code=400, detail="尚未上传文档，请先 POST /upload")


def _get_retriever(strategy: str, top_k: int):
    """
    工厂函数：根据策略名称返回对应的检索 lambda。

    返回一个 callable(query) -> List[Document]，
    调用方不需要关心不同策略的参数差异，统一接口调用。
    """
    from src.retrieval import (
        vector_search, bm25_search, hybrid_search,
        two_stage_retrieve, hyde_retrieve,
    )
    idx  = rag["index"]
    cks  = rag["chunks"]
    bm25 = rag["bm25"]
    si   = rag["summary_index"]
    sc   = rag["summary_chunks"]

    if strategy == "vector":
        return lambda q: vector_search(q, idx, cks, top_k=top_k)
    elif strategy == "bm25":
        return lambda q: bm25_search(q, bm25, cks, top_k=top_k)
    elif strategy == "reranker":
        return lambda q: two_stage_retrieve(q, idx, bm25, cks, top_k=top_k)
    elif strategy == "hyde":
        return lambda q: hyde_retrieve(q, idx, cks, top_k=top_k)
    elif strategy == "hierarchical":
        if si is None:
            raise HTTPException(status_code=400, detail="摘要层索引未构建，请先切换到 hierarchical 策略并上传文档")
        from src.hierarchical import hierarchical_retrieve
        return lambda q: hierarchical_retrieve(q, si, sc, idx, cks, top_k=top_k)
    else:  # hybrid（默认）
        return lambda q: hybrid_search(q, idx, cks, bm25, top_k=top_k)


def _get_memory(strategy: str):
    """获取指定策略的对话记忆，首次访问时自动创建。"""
    from src.generation import ConversationMemory
    if strategy not in memories:
        # max_raw_turns=3：保留最近 3 轮原文，更早的轮次压缩为摘要
        memories[strategy] = ConversationMemory(max_raw_turns=3)
    return memories[strategy]


def _build_system_prompt(strategy: str, docs) -> tuple[str, list[int]]:
    """构建含上下文和对话历史的 system prompt，返回 (system_content, sources)。"""
    from src.generation import build_context, CHAT_SYSTEM_TEMPLATE
    context = build_context(docs)
    sources = sorted({doc.metadata["page"] for doc in docs})
    memory  = _get_memory(strategy)
    system_content = CHAT_SYSTEM_TEMPLATE.format(
        chat_history=memory.format_history(),
        context=context,
    )
    return system_content, sources


# ─────────────────────────────────────────────
# 路由
# ─────────────────────────────────────────────

@app.get("/")
def index():
    """返回前端页面（单页应用）。"""
    return FileResponse("static/index.html")


@app.get("/health")
def health():
    """健康检查接口，前端可用于轮询判断服务状态。"""
    return {
        "status":     "ok",
        "has_index":  rag["index"] is not None,
        "chunks":     len(rag["chunks"]) if rag["chunks"] else 0,
    }


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    """
    上传 PDF，解析分块并构建 FAISS + BM25 索引。
    若策略为 hierarchical，同时构建摘要层（耗时较长）。
    """
    from src.ingestion import ingest
    from src.retrieval import build_bm25

    # 先把文件内容读入内存，再写到临时文件
    # 原因：UploadFile 是异步流，ingest() 是同步函数，需要文件路径而非流对象
    content = await file.read()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(content)
        tmp_path = tmp.name   # 记录临时文件路径，finally 块里负责清理

    try:
        os.makedirs("data", exist_ok=True)

        # ── 为什么用 run_in_executor？ ──
        # ingest() 是同步（阻塞）函数，内部有大量 CPU 计算（FAISS）和 I/O 等待（API 调用）。
        # 在 FastAPI 的异步事件循环里直接调用同步函数会阻塞整个服务器，
        # 导致其他请求无法得到处理。
        # loop.run_in_executor(None, fn) 把同步函数扔到线程池里执行，
        # 事件循环可以继续处理其他请求，等线程完成后再 await 取结果。
        # None 表示使用默认的 ThreadPoolExecutor（通常是 CPU 核心数 * 5 个线程）。
        loop = asyncio.get_event_loop()
        index, chunks = await loop.run_in_executor(
            None,
            lambda: ingest(
                pdf_path=tmp_path,
                index_path="data/rag_index.faiss",
                chunks_path="data/rag_chunks.pkl",
                force_rebuild=True,   # 上传新文件时总是重建，不使用旧索引缓存
            ),
        )
        # BM25 构建也是同步操作（分词 + 统计），同样需要放到线程池
        bm25 = await loop.run_in_executor(None, lambda: build_bm25(chunks))

        pages = len({c["page"] for c in chunks})
        rag.update(index=index, chunks=chunks, bm25=bm25,
                   summary_index=None, summary_chunks=None)
        # 新文档上传后重置所有对话记忆，防止旧文档的历史影响新文档的问答
        memories.clear()

        logger.info(f"上传成功：{file.filename}，{pages} 页，{len(chunks)} chunks")
        return {"filename": file.filename, "pages": pages, "chunks": len(chunks)}
    except Exception as e:
        logger.exception("上传处理失败")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # 无论成功还是失败，都清理临时文件，防止磁盘泄漏
        os.unlink(tmp_path)


@app.post("/query")
async def query(req: QueryRequest):
    """非流式问答接口（备用）。"""
    _require_index()
    from src.generation import generate_answer

    loop     = asyncio.get_event_loop()
    retrieve = _get_retriever(req.strategy, req.top_k)
    # 同样用 run_in_executor 避免同步检索阻塞事件循环
    docs     = await loop.run_in_executor(None, lambda: retrieve(req.question))
    sources  = sorted({doc.metadata["page"] for doc in docs})
    memory   = _get_memory(req.strategy)
    output   = await loop.run_in_executor(
        None, lambda: generate_answer(req.question, docs, memory=memory)
    )
    return {"answer": output["answer"], "sources": sources}


@app.post("/query/stream")
async def query_stream(req: QueryRequest):
    """
    流式问答接口。
    响应格式：纯文本流，最后一个 chunk 为特殊标记：
        |||SOURCES:3,15,22|||
    前端检测到标记后截取页码并从显示文字中去除标记。
    """
    _require_index()

    # 检索是同步操作，放到线程池（与 /query 接口相同）
    loop     = asyncio.get_event_loop()
    retrieve = _get_retriever(req.strategy, req.top_k)
    docs     = await loop.run_in_executor(None, lambda: retrieve(req.question))

    system_content, sources = _build_system_prompt(req.strategy, docs)
    memory = _get_memory(req.strategy)

    async def generate():
        # ── 为什么用 AsyncOpenAI 而不是 OpenAI？ ──
        # 流式生成是一个长时间的异步过程（持续推送 token）。
        # AsyncOpenAI 的 stream 是真正的异步迭代器，每个 yield 点都不会阻塞事件循环，
        # 服务器可以同时处理多个流式响应请求。
        # 如果用同步 OpenAI + run_in_executor，整个流式生成过程会占用线程池中的一个线程，
        # 线程数有限，并发流式请求多时会排队等待。
        client = AsyncOpenAI(
            api_key=os.getenv("ZHIPUAI_API_KEY"),
            base_url="https://open.bigmodel.cn/api/paas/v4/",
        )
        full_text = ""   # 累积完整回答文本，流结束后存入对话记忆
        try:
            stream = await client.chat.completions.create(
                model="glm-4-flash",
                messages=[
                    {"role": "system", "content": system_content},
                    {"role": "user",   "content": req.question},
                ],
                temperature=0.1,
                stream=True,   # 开启流式模式，API 逐 token 推送
            )
            async for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    full_text += delta
                    yield delta   # 立即把这个 token 片段推送给前端
        except Exception as e:
            yield f"\n[生成错误：{e}]"

        # 在线程池中更新记忆（memory.add 可能触发 LLM 摘要压缩，是同步阻塞操作）
        await loop.run_in_executor(None, lambda: memory.add(req.question, full_text))

        # ── 为什么用 |||SOURCES:|| 这种特殊格式？ ──
        # 流式响应是纯文本流，无法用 HTTP header 或 JSON 字段传递来源页码。
        # 在文本流末尾追加一个约定好的特殊标记，前端通过正则检测并解析出页码。
        # ||| 是三个竖线，在自然语言中几乎不会出现，作为分隔符安全可靠。
        # 前端检测到标记后：1）从文本中删除标记，2）解析页码并渲染来源行。
        sources_str = ",".join(map(str, sources))
        yield f"|||SOURCES:{sources_str}|||"

    # ── 为什么用 StreamingResponse？ ──
    # StreamingResponse 让 FastAPI 以 chunked transfer encoding 方式发送响应，
    # 不需要等所有内容准备好再发送，而是生成器每 yield 一段就立刻发出去。
    # media_type 指定为纯文本而不是 text/event-stream（SSE），
    # 前端用 ReadableStream 直接读取字节流，更简单灵活。
    return StreamingResponse(generate(), media_type="text/plain; charset=utf-8")


@app.post("/agent/query")
async def agent_query(req: AgentQueryRequest):
    """
    Agent 模式问答接口。
    整合 rag_search / web_search / calculator 三个工具，
    由 ReAct Agent 自动选择工具并推理作答。

    返回：
        {
            "answer":          str,        # 最终回答
            "tools_used":      List[str],  # 实际使用的工具名列表
            "thought_process": str,        # 格式化的推理步骤
        }
    """
    _require_index()
    from src.agent import create_agent, run_agent

    loop = asyncio.get_event_loop()

    from src.retrieval import hybrid_search
    from src.generation import build_context

    # ── 强制先检索文档（不依赖 LLM 工具选择）──
    # glm-4-flash 的 function calling 不稳定地遵守 system_prompt 工具顺序，
    # 在 endpoint 里直接调 hybrid_search，把结果注入 Agent 初始消息，
    # 保证文档内容一定被检索到，Agent 只需判断是否还需要 web_search / calculator。
    docs = await loop.run_in_executor(
        None, lambda: hybrid_search(req.question, rag["index"], rag["chunks"], rag["bm25"], top_k=5)
    )
    rag_sources = sorted({d.metadata["page"] for d in docs}) if docs else []
    rag_context = build_context(docs) if docs else ""

    executor = create_agent(rag["index"], rag["chunks"], rag["bm25"])
    result = await loop.run_in_executor(
        None, lambda: run_agent(executor, req.question, rag_context=rag_context, rag_sources=rag_sources)
    )
    return result


@app.post("/reset")
def reset(strategy: Optional[str] = Query(default=None)):
    """
    重置对话记忆。
    - ?strategy=hybrid  → 重置指定策略的 memory
    - 无参数            → 重置所有 memory
    """
    if strategy:
        memories.pop(strategy, None)   # pop 不存在的 key 时不报错（第二个参数是默认值）
        logger.info(f"重置 memory：strategy={strategy}")
    else:
        memories.clear()
        logger.info("重置所有 memory")
    return {"status": "ok"}
