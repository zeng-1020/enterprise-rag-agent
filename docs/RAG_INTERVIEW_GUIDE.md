# 企业多租户 RAG 项目面试指南

这个项目把企业 PDF 变成可按部门检索的知识库。管理员上传资料，员工发起提问，后端只从当前授权部门的有效资料中找依据，再流式返回答案。**入库负责建立索引，问答负责把命中的证据转成带引用的答案**。

## 1. 项目结构与技术选型

```text
RAG/
├── index.html                 # 登录、文档管理、流式问答
├── app/
│   ├── main.py                 # FastAPI 入口，初始化账号库和 Agent
│   ├── config.py               # 模型、检索、OCR、鉴权等配置
│   ├── api/
│   │   ├── auth.py             # 登录、JWT 鉴权和账号管理
│   │   ├── documents.py        # 上传、查询、迁移和删除文档
│   │   ├── chat.py             # 部门授权、启动一次问答、返回 SSE
│   │   └── dify.py             # Dify 外部知识库检索
│   ├── agent/
│   │   ├── state.py / graph.py # 状态定义、节点和条件分支
│   │   ├── nodes.py            # 摘要、补全、检索、判定、重写、生成和拒答
│   │   ├── history.py / context.py  # 对话历史、父块去重与用量统计
│   │   └── citations.py / stream.py # 引用核对、计时与流式事件适配
│   └── core/
│       ├── pdf_parser.py / ocr.py / chunking.py # PDF 转文本与切块
│       ├── embedding.py / llm.py               # 模型客户端
│       ├── retriever.py / bm25.py               # Qdrant 与关键词索引
│       └── hybrid.py / rerank.py                # 混合检索与可选精排
├── scripts/                    # 自检、评测、Qdrant 启停和服务重启
├── tests/fixtures/             # 12 份虚构资料、120 道评测题
├── docs/RAG_TEST_REPORT.md     # 检索、接口与性能实测
└── README.md / OPTIMIZATION.md  # 运行指南与评测记录
```

| 技术 | 在项目里解决的问题 |
|---|---|
| Python、FastAPI、Pydantic、JWT | 写 HTTP 接口、校验请求、确定用户角色与部门。员工的检索部门由服务端取自登录态，管理员显式选择部门。 |
| PyMuPDF、pymupdf4llm、RapidOCR | 将 PDF 文本层转成 Markdown，对符合条件的扫描页或图片区域补 OCR。当前 OCR 主要提取字，复杂表格和图表仍可能漏掉关键关系。 |
| OpenAI 兼容接口、Qdrant | Embedding 将问题和子块映射到同一向量空间。Qdrant 存向量与元数据，在部门及有效状态过滤下做余弦检索。聊天模型负责判断和生成，可与 Embedding 使用不同供应商。 |
| BM25Plus、RRF、Rerank | BM25 补术语、编号等字面匹配，RRF 按名次融合两路候选，可选 Rerank 再评估问题和候选的相关性。 |
| LangChain、LangGraph、SQLite | LangChain 提供模型接口。LangGraph 管理状态、条件分支和重试。SQLite 检查点保存会话状态，账号存储也使用 SQLite。 |
| tiktoken、SSE、原生 JavaScript | tiktoken 估算模型上下文开销。SSE 把后端状态和答案增量推给浏览器，页面用 `fetch` 读取响应流。 |

## 2. 数据如何入库

```mermaid
flowchart LR
    A["管理员上传 PDF"] --> B["临时文件与原文件 SHA-256"]
    B --> C["解析文本层／需要时 OCR"]
    C --> D["Markdown → 父块与子块"]
    D --> E{"有效版本一致且分块齐全？"}
    E -->|是| F["unchanged"]
    E -->|否| G["批量向量化子块"]
    G --> H["分批暂存新点，查询不可见"]
    H --> I["确认批次写入，启用新点并停用旧点"]
    I --> J["失效部门 BM25 缓存 → created 或 updated"]
    H -->|失败| K["尝试清理暂存点"]
    I -->|失败| L["尝试恢复原版本并清理新点"]
```

- **为什么切两层？** 子块短，能精确命中条款。父块保留同一章节里的门槛、时间和例外。先按 Markdown 一、二级标题拆父块，再按 `CHUNK_SIZE=200`、`CHUNK_OVERLAP=50` 滑窗切子块。物理页区间在解析时记录，切块时按位置映射，避免重复段落定位到错误页。[切块实现](../app/core/chunking.py)
- **怎么避免同一文件重复付费？** `doc_hash` 标记原文件，`ingest_hash` 还纳入解析文本、页区间、切块参数、模型及维度。同部门同文档的有效点数量和入库指纹匹配，就跳过 Embedding。重新解析和 OCR 仍有本地开销。[上传入口](../app/api/documents.py)
- **上传中断怎么办？** 单进程按部门和文档串行更新，分批暂存独立点，切换时保护检索读取。写入异常走补偿。数据库持续不可用或进程崩溃时仍须核对版本，这是多步写入的局限。[版本管理](../app/core/retriever.py)
- **客户端拿到什么？** `POST /api/docs/upload` 返回状态、父子块数、写入及停用数量、OCR 诊断与告警。请求结束清理临时文件，前端可依据索引文本核对页码，无法直接打开原 PDF。

## 3. 一次问答的调用与返回

```mermaid
flowchart TD
    A["POST /api/chat → JWT、部门、会话及字符数校验"] --> S["summarize 超出窗口的历史"]
    S --> B["condense 按需补全追问"]
    B --> C["retrieve 并行向量检索与 BM25，融合后可选精排"]
    C --> D["evaluate 资料能支持至少一项吗？"]
    D -->|YES| E["generate 用相同证据流式作答"]
    D -->|NO 且有候选与剩余次数| F["rewrite 改写检索词"]
    F -->|新查询| C
    F -->|重复或为空| G["abstain 固定拒答"]
    D -->|空库或用完重试次数| G
    E --> H["SSE 答案增量和结束信息"]
    G --> H
```

### 谁调用了哪些工具

**LangGraph 按显式条件边调度节点。** 检索、精排和模型客户端都由代码调用。模型只负责摘要、追问补全、证据判定、查询改写和生成。这个分工让部门过滤、重试上限和引用核对可以独立测试。

1. **建立会话边界。** JWT 校验后查账号状态。员工使用所属部门，管理员显式选部门。服务端根据账号、创建时间、角色、生效部门和对外 `thread_id` 派生检查点键。同会话同一时间只执行一轮。已有消息加本次提问超过 6000 字符时提示新开对话。
2. **理解追问。** SQLite 保存原始消息。最近 6 轮保留原文，更早的轮次压缩到约 500 字摘要。比如“还要另附什么？”需结合上一问“参展时住协议酒店”。历史用于补足对象，事实仍以当轮检索为准。
3. **并行找证据。** `asyncio.to_thread` 把同步检索移出事件循环。查询向量与部门 BM25 并行执行，两路各取 10 个候选，只读取授权部门的有效版本。查询向量化失败时，关键词仍可提供候选。BM25 首次建索引也依赖 Qdrant，单路故障且没有剩余候选要报错。
4. **融合与取证。** RRF 累加各路的 `1 / (60 + 名次)`，使余弦相似度与关键词分数可以按排名融合。精排失败回退 RRF。最多选择 5 个不同父块的代表子块。并行检索跨越本进程的文档发布时重取一次，防止混用新旧版。[混合检索](../app/core/hybrid.py)
5. **判断与生成。** `evaluate` 和 `generate` 使用相同顺序的去重父块。Token 统计只用于观测。证据只能支持一部分时，回答能确认的部分，指出缺口。判定为 NO 时最多改写两次，保留用户原问题。若查询重复或已确认无候选，则提前拒答。[图编排](../app/agent/graph.py) · [提示词](../app/agent/nodes.py)

### API 返回给谁、返回什么

| 入口 | 输入与结果 |
|---|---|
| `POST /api/chat` | 请求头携带 `Authorization: Bearer <token>`，请求体含 `question`、`thread_id`、可选 `dept_id`。管理员须选部门。返回 `text/event-stream`。 |
| `POST /api/docs/upload` | 管理员提交 PDF 与部门，收到版本状态、分块统计和 OCR 诊断的 JSON。 |
| `POST /api/dify/retrieval` | 必须携带独立服务密钥。将 `knowledge_id` 映射到部门，生产还要检查部门白名单。元数据与部门、有效版本共同过滤，直接返回向量召回的 `records[]`，包含子块、分数、标题与元数据。 |

问答过程中，`graph.astream_events` 的节点和模型事件转换成四类 SSE 帧。浏览器原生 `EventSource` 只发 GET，此处用 `fetch` 发 POST，再读取响应流。前端按序拼接 `answer.delta`，用 `done` 结束当前轮次，异常时处理 `error`。

| 事件 | 主要字段 | 含义 |
|---|---|---|
| `status` | `node`、`message` | 当前进度，例如检索或生成 |
| `answer` | `delta` | 答案的文字增量，拒答文案也通过该事件发送 |
| `done` | `thread_id`、`is_relevant`、`retry_count`、`citations`、`retrieval_runs`、`timing` | 结束本轮，返回引用、每轮召回及首段和总耗时。完整答案由前面的增量拼成 |
| `error` | `message` | 流开始后的处理错误。开始前的请求校验或鉴权错误使用 HTTP 状态码 |

**怎么知道引用可信？** 编号来自本轮提示词。服务端先按正文编号查回本部门资料，再逐段核对末尾引文。`citation_status=mapped` 代表编号能映射，`quote_matched=true` 代表原文中能逐字找到引文。两者都不能证明引文支持结论，仍需逐条评审。同一编号可对应多段原文，旧资料没有可靠页码时留空。[引用核对](../app/agent/citations.py)

**如果模型卡住了呢？** 整轮上限 60 秒，单次相关性评估上限 12 秒。超时保留已输出的部分内容，或展示本轮尚待核对的检索片段。不能取上轮历史或已判无关的旧证据。先看 `timed_out` 和 `timing.interrupted_node`，再判断是模型超时、正常拒答还是检索服务异常。[对话接口](../app/api/chat.py) · [流式转换](../app/agent/stream.py) · [Dify 适配](../app/api/dify.py)

## 4. 面试里最值得讲的调优

先定位失败发生在哪一层。文件里找不到信息，先看解析与入库。正确片段没被召回，先看检索。正确片段已进入模型且仍答错，才优先改生成提示词。

| 症状 | 可以怎么调 | 怎么验证 |
|---|---|---|
| 文件里有条款，索引却缺条件或页码 | 对照原件、解析文本和页区间，特别检查表格、跨页、截图和 OCR。 | 核对入库事实和物理页，分开统计原件缺失、识别失败和切块丢失。 |
| 编号、口语或追问找不到正确章节 | 对比向量、BM25、RRF 与精排，观察原问题和独立查询。切块实验在单独集合调整 200/50，保留对照组。 | 比较证据级 Recall@K、首位命中和 MRR，再看跨文档能否找齐。 |
| 找到了证据却拒答或遗漏条件 | 把评估输入、判定和生成引用并排核对。先改提示词与证据选择，积累高质量标注和独立保留集后再评估微调。 | 分别统计可答正确率、部分回答率、有效引用覆盖率和无依据误答。 |
| 首段慢，反复重试 | 先查 `timing.nodes_ms`，再看 `retrieval_runs` 中的向量、BM25、精排耗时与降级记录。 | 统计首段、总耗时的 p50/p95、错误和超时，区分服务端与用户端。 |
| 多进程后版本混乱 | 会话锁、版本检查和 BM25 当前仅进程内有效。扩展前需要共享检查点、跨实例写协调和索引失效机制。 | 并发上传、迁移、回滚和删号重建后，跨实例确认权限及版本。 |

**面试可用的三组数据**，每组回答不同的问题。[测试报告](RAG_TEST_REPORT.md) · [调优记录](../OPTIMIZATION.md)

- 120 道离线合成题中，104 道有依据。混合检索前五父块找齐 102 道。20 道多依据题只用代表子块可找齐 18 道，回填父块找齐 20 道。这是父子切块的直接价值。向量替身采用字符频次，结论限于这个语料和算法。
- 16 道无依据题都能检索到候选。说明相似度和可回答性需要分开判断。真实云端仅用 5 道虚构题，4 道按资料回答，1 道拒答。不能把小样本结果推算为企业回答准确率。
- 本机接口并发测试采用固定模型输出，测 FastAPI、检索、检查点与 SSE 的开销。真实模型首段通常还包括评估和生成等待时间。A/B 时保持题集、索引、模型和评分口径一致。

## 5. 接入 LangSmith 看实际执行

一轮问答是一条 **trace**，其中每个图节点、模型调用或手动记录的检索步骤是一个 **run**。排查时从整条 trace 下钻到具体 run。SQLite 检查点负责会话状态，LangSmith 用来观察执行过程。 [LangSmith 追踪概念](https://docs.langchain.com/langsmith/observability-concepts)

### 第一步：在开发环境跑一条 trace

1. 在 LangSmith 工作区创建 Agent，选一个开发环境，取得 API Key、Agent ID 和环境名。Agent 环境寻址要求 Python SDK 0.14.9 或以上，当前虚拟环境为 0.14.11。若工作区或区域需要指定，再设置 `LANGSMITH_WORKSPACE_ID` 或对应的 `LANGSMITH_ENDPOINT`。如终端已有旧版项目路由变量 `LANGSMITH_PROJECT`、`LANGCHAIN_PROJECT` 或 `LANGCHAIN_SESSION`，先清除以避免路由冲突。
2. 在项目根目录的同一 PowerShell 会话设置变量，然后启动 FastAPI。下面以本机 Qdrant 已启动为前提。单独使用一个测试集合，上传合成 PDF，并在新对话里提问。

```powershell
$key = Read-Host "LangSmith API Key" -AsSecureString
$env:LANGSMITH_API_KEY = [PSCredential]::new("langsmith", $key).GetNetworkCredential().Password
$env:LANGSMITH_TRACING = "true"
$env:LANGSMITH_AGENT_ID = "<Agent ID>"
$env:LANGSMITH_AGENT_ENVIRONMENT = "<开发环境名>"
$env:QDRANT_COLLECTION_PREFIX = "rag_trace_lab"
$env:NO_PROXY = "127.0.0.1,localhost,::1"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8001
```

打开 `http://127.0.0.1:8001/` 测试一轮。应用从现有配置读取问答用的 LLM 和 Embedding 参数。去 LangSmith 中打开该 Agent 环境的 Traces 页面，找到刚发起的一轮。先看经过了哪些节点，再看 `evaluate` 判定、`generate` 输入与输出来对齐证据。Token 数据以供应商实际返回的用量为准。测完停止开发实例，将 `LANGSMITH_TRACING` 设为 `false` 即可结束记录。 [LangGraph 自动追踪](https://docs.langchain.com/langsmith/trace-with-langgraph) · [Agent 环境配置](https://docs.langchain.com/langsmith/log-traces-to-agent)

### 第二步：看清检索和入库的耗时

自动追踪可查看 LangGraph 节点和 LangChain 聊天模型。要把并行检索拆开看，在 `app/core/hybrid.py` 的 `recall` 函数内为两路各加一个 run。下面的示例代替 `try` 内的分支调用，保留原有计时、返回和异常降级逻辑。BM25 线程通过 `copy_context()` 继承追踪上下文。OCR、分块、精排和写入也可用相同方式单独计时。

```python
from langsmith import trace

top_k = settings.vector_top_k if route == "vector" else settings.bm25_top_k
search = retriever.search if route == "vector" else retriever.bm25_search
with trace(f"recall_{route}", inputs={"top_k": top_k}) as run:
    rows = search(query=query, dept_id=dept_id, top_k=top_k)
    run.end(outputs={"hit_count": len(rows)})
```

合成测试可查看完整输入与输出。业务流量先确定允许外发的字段，优先记录命中数、耗时、降级路径和重试次数。可用 `LANGSMITH_HIDE_INPUTS=true` 和 `LANGSMITH_HIDE_OUTPUTS=true` 隐藏整个输入输出，示例中的计数也会随之隐藏。需要保留计数时，可配置只允许安全字段的 metadata，同时检查错误信息。按请求开关追踪时，在 SSE 生成器实际迭代事件流的位置包住 `tracing_context`。 [手动埋点与嵌套 run](https://docs.langchain.com/langsmith/annotate-code) · [追踪数据脱敏](https://docs.langchain.com/langsmith/mask-inputs-outputs)

### 第三步：用 trace 找到该改哪一层

| trace 表现 | 检查顺序 |
|---|---|
| `retrieve` 为空或特别慢 | 检查部门及版本过滤、Embedding 耗时、Qdrant 分支和 BM25 降级。 |
| 检索有结果，但连续 `rewrite` | 对照资料适用对象、条件和补全后的检索词，排查相似主题、错误版本及无证据。 |
| `evaluate=YES`，生成仍漏条件或引错 | 对照生成输入里实际进入模型的编号、证据和最终结论。把失败例纳入评测集。 |

从脱敏失败案例中留出固定测试集，分别记录基线和调优版。先核对数据和指标，再考虑批量对比 LangSmith 实验。 [LangSmith 评测类型](https://docs.langchain.com/langsmith/evaluation-types) · [本项目答案评测脚本](../scripts/eval_answers.py)

## 6. 面试时的 60 秒讲法

> 我做的是一个按部门隔离的 PDF 知识库。上传时解析正文和图片文字，用短子块建立索引，用所属章节补齐条款的适用条件。问答时，我把向量和关键词检索并行执行，合并排名，再让模型判断资料能支持哪些结论。答案逐条标注来源，服务端把编号映射回文件和页码，核对原文。离线测试里，20 道多依据题只看子块有 18 道能找齐证据，补回父块后是 20 道。与此同时，16 道无依据题也都能找到相似片段，所以我保留了证据判定、有限重试和拒答。下一步会用独立业务题验证回答正确率、误答率和延迟。

面试前试着回答这三个问题。**为什么短子块和完整章节各有用处？为什么 RRF 使用名次？已经按部门检索，为什么会话历史还需要独立隔离？**
