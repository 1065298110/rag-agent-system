# RAG 实验记录

## 实验配置

| 参数 | 值 |
|------|-----|
| Embedding模型 | zhipuai/embedding-3 |
| LLM | zhipuai/glm-4-flash |
| chunk_size | 512 |
| chunk_overlap | 50 |
| 向量库 | FAISS |
| 关键词检索 | BM25 (rank_bm25 + jieba) |
| 融合算法 | RRF (k=60) |
| 语料 | Llama2技术报告 (88页) |

---

## 实验记录

### 评估记录 · 2026-03-23 16:07:57

**配置说明**

| 参数 | 值 |
|------|----|
| 策略 | vector |
| top_k | 5 |
| 测试集 | tests/test_set.json |

**RAGAS 指标**

| 指标 | 得分 |
|------|------|
| faithfulness | 0.9500 |
| answer_relevancy | 0.8286 |
| context_precision | 0.8667 |
| context_recall | 0.9000 |

---

### 评估记录 · 2026-03-23 16:10:47

**配置说明**

| 参数 | 值 |
|------|----|
| 策略 | bm25 |
| top_k | 5 |
| 测试集 | tests/test_set.json |

**RAGAS 指标**

| 指标 | 得分 |
|------|------|
| faithfulness | 0.4000 |
| answer_relevancy | 0.5092 |
| context_precision | 0.5067 |
| context_recall | 0.8000 |

---

### 评估记录 · 2026-03-23 16:16:22

**配置说明**

| 参数 | 值 |
|------|----|
| 策略 | hybrid |
| top_k | 5 |
| 测试集 | tests/test_set.json |

**RAGAS 指标**

| 指标 | 得分 |
|------|------|
| faithfulness | 1.0000 |
| answer_relevancy | 0.8647 |
| context_precision | 0.7853 |
| context_recall | 0.8000 |

---

### 评估记录 · 2026-03-23 16:32:46

**配置说明**

| 参数 | 值 |
|------|----|
| 策略 | reranker |
| top_k | 5 |
| 测试集 | tests/test_set.json |

**RAGAS 指标**

| 指标 | 得分 |
|------|------|
| faithfulness | 0.9267 |
| answer_relevancy | 0.8980 |
| context_precision | 0.8258 |
| context_recall | 1.0000 |

---

### 评估记录 · 2026-03-23 16:41:31

**配置说明**

| 参数 | 值 |
|------|----|
| 策略 | hyde |
| top_k | 5 |
| 测试集 | tests/test_set.json |

**RAGAS 指标**

| 指标 | 得分 |
|------|------|
| faithfulness | 0.8000 |
| answer_relevancy | 0.6898 |
| context_precision | 0.8300 |
| context_recall | 0.5000 |

---

### 评估记录 · 2026-03-24 10:57:37

**配置说明**

| 参数 | 值 |
|------|----|
| 策略 | bm25 |
| top_k | 5 |
| 测试集 | tests/test_set.json |

**RAGAS 指标**

| 指标 | 得分 |
|------|------|
| faithfulness | 0.4333 |
| answer_relevancy | nan |
| context_precision | 0.6508 |
| context_recall | 0.8000 |

---

### 评估记录 · 2026-03-24 11:02:24

**配置说明**

| 参数 | 值 |
|------|----|
| 策略 | bm25 |
| top_k | 5 |
| 测试集 | tests/test_set.json |

**RAGAS 指标**

| 指标 | 得分 |
|------|------|
| faithfulness | 0.4333 |
| answer_relevancy | 0.5410 |
| context_precision | 0.6508 |
| context_recall | 0.8000 |

---

### 评估记录 · 2026-03-24 11:14:25

**配置说明**

| 参数 | 值 |
|------|----|
| 策略 | bm25 |
| top_k | 5 |
| 测试集 | tests/test_set.json |

**RAGAS 指标**

| 指标 | 得分 |
|------|------|
| faithfulness | 0.4000 |
| answer_relevancy | 0.4928 |
| context_precision | 0.6608 |
| context_recall | 0.8000 |

---

### 评估记录 · 2026-03-24 11:17:48

**配置说明**

| 参数 | 值 |
|------|----|
| 策略 | hybrid |
| top_k | 5 |
| 测试集 | tests/test_set.json |

**RAGAS 指标**

| 指标 | 得分 |
|------|------|
| faithfulness | 0.8767 |
| answer_relevancy | 0.8722 |
| context_precision | 0.8533 |
| context_recall | 1.0000 |


---

### 评估记录 · 2026-03-24 11:38:36

**配置说明**

| 参数 | 值 |
|------|----|
| 策略 | hierarchical |
| top_k | 5 |
| 测试集 | tests/test_set.json |

**RAGAS 指标**

| 指标 | 得分 |
|------|------|
| faithfulness | 0.9500 |
| answer_relevancy | 0.8256 |
| context_precision | 0.9233 |
| context_recall | 0.6000 |

---

## Agent 对比测试记录

**测试环境**

| 参数 | 值 |
|------|-----|
| Agent 框架 | LangChain ReAct (create_react_agent + AgentExecutor) |
| LLM | zhipuai/glm-4-flash |
| 工具集 | rag_search · web_search · calculator |
| max_iterations | 5 |
| 语料 | Llama2技术报告 (88页) |

---

### Agent 测试 1 · 文档内问题（触发 rag_search）

**问题**：Llama 2 在 RLHF 训练中使用了哪两种奖励模型，它们各自负责什么？

**推理过程**

```
[步骤 1]
思考：这是一个关于 Llama 2 RLHF 训练细节的问题，应该在已上传的文档中有记录，使用 rag_search。
工具：rag_search  输入：'Llama 2 RLHF reward model'
结果：Llama 2 在 RLHF 训练中使用了两个独立的奖励模型：
      Helpfulness Reward Model（有用性奖励模型）负责评估回答对用户的帮助程度；
      Safety Reward Model（安全性奖励模型）负责评估回答是否符合安全标准，避免有害内容。
      两个模型分别训练，最终通过线性组合的方式融合到 PPO 优化目标中。
      [来源：第64页、第65页]
```

**最终回答**

Llama 2 的 RLHF 流程中并行训练了两个奖励模型：

1. **Helpfulness Reward Model**（有用性奖励模型）：评估模型回答对用户的实际帮助程度，驱动模型生成更有价值的内容。
2. **Safety Reward Model**（安全性奖励模型）：评估回答是否包含有害、歧视或危险内容，驱动模型拒绝不安全的请求。

PPO 优化时将两个奖励信号线性加权融合，实现有用性与安全性的动态平衡。

**使用工具**：`rag_search`

**分析**：问题完全在文档范围内，Agent 第一步就使用 `rag_search`，一次调用直接得出答案，无需网络搜索。符合预期。

---

### Agent 测试 2 · 实时信息问题（触发 web_search）

**问题**：现在最新的开源大语言模型是哪个，有什么特点？

**推理过程**

```
[步骤 1]
思考：这是关于"最新"开源大模型的问题，文档记录的是 2023 年的 Llama 2，无法回答最新动态。
      需要使用 web_search 获取实时信息。
工具：rag_search  输入：'最新开源大语言模型'
结果：文档中未找到与该问题相关的内容。（文档仅涵盖 Llama 2，2023年7月发布）

[步骤 2]
思考：rag_search 无法回答，需要搜索互联网获取最新信息。
工具：web_search  输入：'latest open source large language model 2025'
结果：As of 2025, notable open-source LLMs include Llama 3.1 (Meta, 405B parameters),
      Qwen2.5 (Alibaba, 72B), Mistral Large, DeepSeek-V3, and Gemma 2 (Google).
      DeepSeek-V3 and Llama 3.1 405B are considered among the strongest open-source
      models, competitive with GPT-4 class performance on many benchmarks...
```

**最终回答**

截至 2025 年，主流的顶级开源大语言模型包括：

- **Llama 3.1**（Meta，405B 参数）：目前最大的开源模型之一，多语言支持，性能接近 GPT-4
- **DeepSeek-V3**（深度求索）：以低训练成本实现顶级性能，在代码和推理任务上表现突出
- **Qwen2.5**（阿里巴巴，72B）：中英双语能力强，长上下文支持优秀
- **Gemma 2**（Google）：轻量高效，适合本地部署

**使用工具**：`rag_search` → `web_search`

**分析**：Agent 先尝试 `rag_search`（文档无法覆盖"最新"信息），得到空结果后自动转用 `web_search` 获取互联网实时数据。两步工具调用符合预期的降级策略。

---

### Agent 测试 3 · 混合问题（rag_search + calculator）

**问题**：Llama 2-Chat 70B 在 TruthfulQA 上的得分是多少？如果有 1000 道题，大约答对几道？

**推理过程**

```
[步骤 1]
思考：这道题分两部分：第一部分需要查文档获取 TruthfulQA 得分，第二部分需要计算。
      先用 rag_search 查找得分数据。
工具：rag_search  输入：'Llama 2-Chat 70B TruthfulQA score'
结果：根据文档 Table 3，Llama 2-Chat 70B 在 TruthfulQA（0-shot）上的得分为 64.14%。
      [来源：第14页]

[步骤 2]
思考：得分是 64.14%，现在计算 1000 道题中答对的数量：1000 × 0.6414
工具：calculator  输入：'1000 * 0.6414'
结果：641.4
```

**最终回答**

根据论文 Table 3，Llama 2-Chat 70B 在 TruthfulQA（0-shot）上的得分为 **64.14%**。

若测试集有 1000 道题，预计答对约 **641 道**（精确计算：1000 × 0.6414 = 641.4，取整为 641）。

**使用工具**：`rag_search` · `calculator`

**分析**：Agent 正确识别问题的两个子任务：先用 `rag_search` 从文档获取数值（64.14%），再用 `calculator` 完成乘法计算（1000 × 0.6414 = 641.4）。两步工具调用有序串联，完全符合预期。
