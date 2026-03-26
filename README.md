# Multi-Strategy RAG + Agent System

基于 Llama2 技术报告构建的多策略 RAG 智能问答系统，实现 8 种检索策略的系统对比实验，并引入 Agent 架构支持多工具协同问答。

## 项目特性

- **多策略检索**：向量检索 / BM25 / RRF混合 / Reranker二阶段精排 / HyDE查询改写 / 层级索引
- **量化评估**：基于 RAGAS 框架对 Faithfulness / Answer Relevancy / Context Precision / Context Recall 四项指标进行系统对比
- **Agent 架构**：ReAct 框架 + 三工具协同（rag_search / web_search / calculator）
- **工程完整**：FastAPI 服务化 + 流式输出 + 引用溯源 + 多轮对话记忆

## 实验结果

| 配置 | Faithfulness | Answer Relevancy | Context Precision | Context Recall |
|------|:-----------:|:---------------:|:----------------:|:-------------:|
| 纯向量检索 | 0.95 | 0.83 | 0.87 | 0.90 |
| 纯 BM25 | 0.40 | 0.51 | 0.51 | 0.80 |
| 混合检索（RRF） | 1.00 | 0.86 | 0.79 | 0.80 |
| 混合 + Reranker | 0.93 | **0.90** | 0.83 | **1.00** |
| HyDE | 0.80 | 0.69 | 0.83 | 0.50 |
| 层级索引 | 0.95 | 0.83 | **0.92** | 0.60 |

**推荐策略：混合 + Reranker**，Context Recall 1.00，Answer Relevancy 0.90。

## 技术栈

- **检索**：FAISS · BGE-M3 · BM25（rank-bm25 + nltk） · BGE-Reranker-v2-m3
- **框架**：LangChain · FastAPI · HuggingFace Transformers
- **评估**：RAGAS
- **LLM**：智谱 GLM-4-Flash

## 项目结构
```
rag-agent-system/
├── src/
│   ├── ingestion.py       # 文档解析、分块、建索引
│   ├── retrieval.py       # 六种检索策略实现
│   ├── generation.py      # 生成、引用溯源、多轮记忆
│   ├── hierarchical.py    # 层级索引
│   ├── evaluation.py      # RAGAS 评估 pipeline
│   └── agent.py           # ReAct Agent + 多工具
├── static/
│   └── index.html         # 前端界面
├── tests/
│   └── test_set.json      # 测试集
├── experiments/
│   └── results.md         # 完整实验记录
├── server.py              # FastAPI 服务
├── main.py                # 命令行入口
└── .env.example           # 环境变量模板
```

## 快速开始

**1. 安装依赖**
```bash
pip install -r requirements.txt
```

**2. 配置环境变量**
```bash
cp .env.example .env
# 填入你的智谱 API Key
```

**3. 启动服务**
```bash
uvicorn server:app --reload --port 8000
```

**4. 访问前端**

打开浏览器访问 `http://localhost:8000`，上传 PDF 后即可开始问答。

**5. 命令行模式**
```bash
# 运行评估实验
python main.py --mode eval --strategy reranker

# 多轮对话模式
python main.py --mode chat --strategy reranker
```

## 关键发现

- **HyDE 在专业技术文档上失效**：Context Recall 从 0.90 降至 0.50，原因是 LLM 生成的假设答案与学术文档表达风格差距大，导致向量空间偏移
- **BM25 分词器需匹配文档语言**：jieba 处理英文文档导致 Faithfulness 仅 0.40，换用 nltk 后 Context Precision 提升 27%
- **Agent 工具调用的工程化补偿**：glm-4-flash function calling 对软性约束不敏感，将架构调整为确定性预检索 + Agent 仅负责补充决策，系统行为可预测
