# 企业级多租户 RAG 知识库问答系统

管理员把 PDF 按部门入库，员工登录后提问。系统并行检索向量和关键词，合并候选并按需精排，再判断资料能回答哪些问题。回答流式显示，点击编号可以核对来源文件、页码范围和对应原文。

[运行与配置](#5-快速开始) · [面试指南](docs/RAG_INTERVIEW_GUIDE.md) · [测试报告](docs/RAG_TEST_REPORT.md) · [调优路线](OPTIMIZATION.md)

## 1. 功能概览

| 能力 | 说明 |
|---|---|
| 多租户 RAG | 单集合 `{QDRANT_COLLECTION_PREFIX}_chunks`，所有检索强制带 `dept_id` 过滤 |
| 登录鉴权 | JWT（HS256）+ OAuth2 表单登录；管理员 / 员工两种角色 |
| 账号管理 | SQLite 账号库，PBKDF2-HMAC-SHA256 密码哈希；管理员可增删员工账号 |
| 租户策略 | 员工部门由 Token 决定，请求体中的 `dept_id` 会被忽略；管理员可切换任意部门 |
| 文档入库 | PDF 上传、解析为 Markdown、Parent-Child 切块、Embedding、Qdrant 版本控制 |
| 扫描件 OCR | RapidOCR 本地识别；支持扫描页整页 OCR 和文本页内嵌图片区域 OCR |
| 混合检索 | 向量和关键词双路召回，RRF 融合，可选精排，按父块选取代表性证据 |
| Agent 编排 | `summarize → condense → retrieve → evaluate → generate`，检索不相关时自动 `rewrite` 重试 |
| 上下文治理 | 最近 6 轮原文 + 滚动摘要、单轮 60s 超时分层降级、会话 6000 字符上限、零证据拒答 |
| 流式输出 | SSE 推送 `status / answer / done / error` |
| 知识库工作台 | 知识库问答、按角色提供文档与用户管理，支持浅色和深色主题 |
| Dify 适配 | `POST /api/dify/retrieval`，把 `knowledge_id` 映射为 `dept_id` |
| 运维脚本 | 一键启动、重启、鉴权 / 上传 / 检索 / SSE / OCR 冒烟测试 |

## 2. 技术栈

| 模块 | 选型 |
|---|---|
| 运行时 | Python 3.12，Windows 11 + PowerShell 5.1 |
| Web 框架 | FastAPI + Uvicorn |
| Agent 编排 | LangGraph（异步节点、条件路由、重试） |
| 状态持久化 | AsyncSqliteSaver 保存会话状态，按账号、角色、部门和会话号隔离 |
| 向量库 | Qdrant（本地 Windows 二进制，单集合 + `dept_id` 过滤） |
| LLM / Embedding | OpenAI 兼容协议，模板采用 DeepSeek Flash 和 BAAI/bge-m3（1024 维） |
| 文档解析 | PyMuPDF + pymupdf4llm |
| OCR | RapidOCR（可选依赖，本地 ONNX，CPU 运行） |
| 检索 | Qdrant 向量检索 + 内存 BM25 + RRF；可选云端 Rerank |
| 上下文治理 | tiktoken 计数，失败自动降级为字符启发式估算 |
| 流式输出 | SSE（sse-starlette） |
| 前端 | 单文件 `index.html`，原生 HTML、CSS 和 JavaScript |

## 3. 架构与核心流程

### 3.1 文档入库

```text
POST /api/docs/upload（管理员）
  └─ 保存临时文件 + 原始文件 SHA-256
       └─ PDF 页级诊断
            ├─ 文本页 → pymupdf4llm 提取文本层
            ├─ 空白页 → 跳过
            └─ 扫描页 / 大图 → OCR 识别
       └─ 按页序合并 Markdown
            └─ Parent-Child 切块
                 └─ Embedding → Qdrant（doc_hash / ingest_hash 版本控制）
```

- 按 Markdown `#` 和 `##` 切分父块，默认每 200 个字符切一个子块，相邻子块重叠 50 个字符。子块用于检索，命中后回填 `parent_text`。
- 解析器记录各物理页对应的字符区间。带页信息的新分块保存 `page_start/page_end`、`parent_page_start/parent_page_end` 和 `chunk_type`。页码从 1 开始，可能与文档印刷页码不同。
- 同部门同文档的有效点数和入库哈希均一致时返回 `unchanged`，跳过向量化。更新时先暂存独立 ID 的新点，确认每批写入，再在进程内锁保护下启用新点、停用旧点，清除对应部门的 BM25 缓存。出错时尝试恢复旧版并清理新点。
- 请求结束后清理临时 PDF。已有索引可继续读取，缺失的页码留空。显式重新上传旧版文件会按新指纹重新处理，可能产生 Embedding 费用。

### 3.2 多租户与鉴权

登录流程：

```text
POST /api/auth/login（application/x-www-form-urlencoded）
  └─ 校验用户名密码（PBKDF2）
       └─ 签发 JWT，含 sub / role / dept_id / account_created_at / iat / exp
            └─ 前端后续请求携带 Authorization: Bearer <token>
```

租户边界：

- **员工**：JWT 中固定 `dept_id`，对话接口强制使用该部门，请求体里的 `dept_id` 会被忽略；
- **管理员**：JWT 中无固定部门，调用对话接口时必须显式指定 `dept_id`，可切换部门；
- **文档接口**：上传、列表、部门聚合、迁移、删除全部仅限管理员；
- **部门 ID** 统一去首尾空白并转小写。Qdrant 的 keyword 过滤区分大小写。
- **会话归属** 由服务端根据账号名、账号创建时间、角色、生效部门和客户端 `thread_id` 共同确定。删号重建无法复用原凭证或历史。旧令牌需重新登录，缺少归属信息的旧检查点保留在库中，不自动恢复。

### 3.3 扫描件 OCR

OCR 是入库预处理层，不影响后续切块与检索协议。

**页级诊断（始终执行）**

| 页面情况 | 判定 | 处理 |
|---|---|---|
| 文本字符数 ≥ `OCR_MIN_TEXT_CHARS` 且不是图片主导页 | 文本页 | 保留原文本 |
| 文本字符数 < `OCR_MIN_TEXT_CHARS` 且有图片 | 扫描页 | 整页 OCR |
| 图片面积 ≥ `OCR_IMAGE_AREA_RATIO` 且文本较少 | 图片主导页 | 整页 OCR |
| 文本页中单张图片面积 ≥ `OCR_IMAGE_REGION_MIN_AREA_RATIO` | 图片区域 | 只 OCR 该图片区域，追加到页面文本 |
| 无文本且无图片 | 空白页 | 跳过 |

**OCR 模式**

- `OCR_MODE=auto`：识别无文本层扫描页，以及文本页中的大图区域；
- `OCR_MODE=force`：所有含图片的页面整页重新识别，适合已有 OCR 文本层但质量很差的 PDF；
- `OCR_MODE=off`：只做页级诊断，不执行识别；扫描页会在 `warnings` 中提示未入库。

**其他行为**

- 默认使用 RapidOCR，中文 + 英文，`OCR_DPI=200`；小字文档可调到 300；
- OCR 结果过滤低置信度行，并按坐标恢复阅读顺序；
- 扫描页用 `## 第 N 页（OCR）` 作为父块边界，避免整份扫描件变成一个超大父块；
- 文本页中的图片区域识别结果放在 `[图片 N OCR]` 标记下，原正文保留；
- 单页失败不会中断整份文档，失败页写入 `ocr.pages_failed`；
- 超过 `OCR_MAX_PAGES` 或 `OCR_TIMEOUT_SECONDS` 会返回明确错误；
- OCR 只提取图片中的文字，不识别图表趋势、人物、场景等视觉语义。

### 3.4 混合检索

```text
用户查询
  ├─ 向量检索（VECTOR_TOP_K，语义匹配）
  ├─ BM25 检索（BM25_TOP_K，关键词 / 编号 / 专有名词）
  └─ RRF 融合（RRF_K）
       └─ 可选 Rerank 精排
            └─ 每个父块选取排名最高的子块，最多返回 FINAL_TOP_K 条
```

- 两路并行召回，均限定当前部门的有效分块。一次并行检索跨越本进程的部门版本切换时，会丢弃候选，最多重新召回一次，可能多一次查询向量化。持续更新或故障导致无可用候选时，SSE 返回 `error.code=retrieval_unavailable`。单路异常时可用另一路的候选。
- BM25 按部门懒加载索引，支持中文二元组、英文和数字词项。全角字符按兼容等价形式匹配，小语料中高频的匹配词项仍可召回。
- RRF 中每个子块在同一路召回只计一次。最终为每个命中的父块保留排名最高的子块，避免同一章节挤占多个返回名额。
- `RERANK_API_KEY` 留空时采用 RRF 顺序。精排客户端按需建立并复用 HTTP 连接池，应用关闭时释放。精排不可用，或结果不足以覆盖目标数量的父块时，回退至 RRF。[HTTPX 客户端](https://www.python-httpx.org/advanced/clients/)
- 存量向量和切块可直接使用，BM25 在服务进程内从当前有效分块构建。

关键词评分复用 `rank_bm25` 的 `BM25Plus`，使用 `delta=0` 使未匹配词项的分数为零。检索阶段的实现参考见 [rank_bm25 的评分源码](https://github.com/dorianbrown/rank_bm25/blob/master/rank_bm25.py#L950-L984)、[Haystack 的 RRF 实现](https://github.com/deepset-ai/haystack/blob/main/haystack/components/joiners/document_joiner.py) 和 [Qdrant 的结果分组文档](https://qdrant.tech/documentation/search/hybrid-queries/#grouping)。

### 3.5 Agent 流程

```text
summarize
  └─ 超过 6 轮的早期对话滚动压缩为摘要（最近 6 轮保留原文）
       └─ condense
            └─ 结合摘要与最近 6 轮对话，把追问补全成可独立检索的查询
                 └─ retrieve（按 dept_id 检索）
                      └─ evaluate（是否有资料支持至少一项所问）
                           ├─ YES → generate（使用全部检索资料 + 对话历史流式生成）
                           ├─ NO 且有候选、尚可重试 → rewrite → 新查询再检索
                           └─ 空库、改写重复或已重试 2 次 → abstain → 结束
```

- 追问补全用于明确所问对象。相关性评估和答案生成都保留用户原话，事实依据来自当轮检索资料。补全失败时使用原问题。
- 部分证据可支持部分回答。逐项给出能确认的内容和引用，再说明缺少哪些信息。资料有矛盾且无法判断适用规则时，呈现各自依据和不确定性。
- 事实结论后标注 `[n]`，末尾按编号逐行给出原文。服务端按本轮使用的资料核对编号和逐字摘录，生成 `citations`。同一编号支持多段引文，未逐字匹配时仅展示检索片段。编号映射成功不能证明结论本身正确。

### 3.6 上下文治理与对话窗口

- **不设 Token 上限**：检索命中的父块去重后全部进入评估与生成，不再按 Token 预算裁剪或丢弃；
- **最近 6 轮 + 滚动摘要**：一轮 = 一次用户提问 + 对应助手回答。最近 6 轮保留原文，更早的轮次增量合并进摘要（约 500 字内），摘要与最近 6 轮原文同时用于 `condense` 与 `generate`；`evaluate` 仍只看本轮问题与资料；
- **历史不作为事实依据**：生成 Prompt 的对话历史仅用于理解指代，引用与结论仍必须来自本轮参考资料；
- **超时处理** 整轮最多 60 秒，单次评估最多 12 秒，两个限制以先到者为准。已开始生成时保留已有内容并提示不完整。若评估或生成尚无输出，最多返回 3 个待核对的父块节选，每块最多 300 字。尚无可用资料或正在改写时直接提示超时。`done.timed_out=true`，中断节点见 `timing.interrupted_node`。
- **会话累计 6000 字符上限**：同一 `thread_id` 内所有用户提问与助手回答的原始字符累计，提交本轮后超过 `CONVERSATION_MAX_CHARS` 则不执行图，直接返回“请开启新一轮会话”的提醒，`done` 带 `window_limit_exceeded=true`；
- `done` 事件的 `context_usage` 记录保留块数、Token 与字符用量（仅观测，不参与取舍）；
- `LLM_MAX_TOKENS`（默认 2048）仍限制单次回答生成长度。

### 3.7 SSE 协议

`POST /api/chat` 返回 `text/event-stream`，每个事件的 `data` 为 JSON：

| 事件 | 说明 |
|---|---|
| `status` | 节点状态，例如 `{"node":"retrieve","message":"正在检索知识库…"}` |
| `answer` | 模型输出增量 `{"delta":"..."}`，前端按序拼接 |
| `done` | 本轮结束，包含 `thread_id`、`dept_id`、`is_relevant`、`retry_count`、`context_usage` 等 |
| `error` | 流开始后的错误，如同一会话仍有请求执行中。收到后结束，后续没有 `done` |

浏览器原生 `EventSource` 只支持 GET，因此控制台和 `/demo` 使用 `fetch` + `ReadableStream` 消费 SSE。SSE 每 15 秒发送注释帧，避免代理断开长连接。

## 4. 目录结构

```text
.
├─ app/
│  ├─ api/
│  │  ├─ auth.py          # JWT 登录、当前用户、账号管理
│  │  ├─ chat.py          # POST /api/chat，SSE 流式问答
│  │  ├─ documents.py     # 上传、文档列表、部门聚合、迁移、删除
│  │  ├─ dify.py          # Dify 外部知识库检索适配
│  │  ├─ demo.py          # GET /demo，浏览器调试页
│  │  └─ deps.py          # Agent 图依赖注入
│  ├─ agent/
│  │  ├─ state.py         # AgentState
│  │  ├─ nodes.py         # summarize / condense / retrieve / evaluate / rewrite / generate / abstain
│  │  ├─ context.py       # 父块去重与上下文用量统计（不做 Token 裁剪）
│  │  ├─ history.py       # 最近对话轮次拆分、滚动摘要辅助
│  │  ├─ citations.py    # 证据编号、原文核对与页码范围
│  │  ├─ stream.py        # LangGraph 事件流转 SSE 事件、单轮超时降级
│  │  └─ graph.py         # 图组装、条件路由、AsyncSqliteSaver
│  ├─ core/
│  │  ├─ embedding.py     # Embedding 客户端（分批 + 重试）
│  │  ├─ chunking.py      # Parent-Child 切块
│  │  ├─ pdf_parser.py    # PDF 文本层解析
│  │  ├─ ocr.py           # 页级诊断、扫描页 / 图片区域 OCR
│  │  ├─ retriever.py     # Qdrant 检索、版本控制、BM25 数据源
│  │  ├─ bm25.py          # BM25 索引
│  │  ├─ hybrid.py        # 向量 + BM25 + RRF + Rerank
│  │  ├─ rerank.py        # Rerank 客户端（可降级）
│  │  ├─ tenant.py        # dept_id 统一小写与校验
│  │  ├─ user_store.py    # SQLite 账号库与 PBKDF2 哈希
│  │  └─ llm.py           # ChatOpenAI 兼容客户端
│  ├─ config.py           # pydantic-settings 配置
│  └─ main.py             # FastAPI 入口与 lifespan
├─ scripts/
│  ├─ qdrant.ps1          # 本地 Qdrant 启停
│  ├─ restart.ps1         # 重启 Qdrant / FastAPI
│  ├─ auth_smoke.py       # 鉴权与角色隔离冒烟
│  ├─ upload_smoke.py     # 上传、版本、迁移、删除冒烟
│  ├─ hybrid_smoke.py     # 向量 / BM25 / RRF / Rerank 自检
│  ├─ dify_smoke.py       # Dify 检索契约冒烟
│  ├─ sse_smoke.py        # SSE 事件冒烟
│  ├─ context_smoke.py    # 无 Token 裁剪、6 轮摘要、字符上限、超时降级自检
│  ├─ pdf_ocr_diagnose.py # 单份 PDF 页级诊断 / OCR 预览
│  ├─ benchmark_rag.py    # 合成数据、检索对照与回环接口测试
│  ├─ eval_local_evidence.py # 本地 PDF 标注词覆盖
│  ├─ eval_sample.py      # 5 道虚构题的云端联调
│  ├─ eval_retrieval.py   # JSONL 评测集：向量 / BM25 / RRF / Rerank 对比
│  ├─ eval_answers.py     # 答案生成、Faithfulness / 幻觉率评测
│  ├─ eval_image_recall.py # 图片题：文档命中与图片证据召回
│  ├─ eval_query_expansion.py # 1/2/3 条查询扩展对比
│  ├─ normalize_dept_ids.py # 存量 dept_id 小写迁移
│  ├─ smoke_test.py       # 核心链路冒烟（会重建集合）
│  └─ list_documents.py   # 查询已入库文档
├─ tests/                 # unittest 与 fixtures 合成语料、题库
├─ docs/                  # 面试指南、测试报告和归档文档
├─ tools/qdrant/          # Qdrant 二进制与本地存储（不提交）
├─ data/                  # 会话检查点、账号库（不提交）
├─ tmp/                   # 上传临时目录（不提交）
├─ index.html             # 单文件知识库工作台
├─ start.bat / start.ps1  # Windows 一键启动
├─ requirements.txt       # 基础依赖
├─ requirements-ocr.txt   # OCR 可选依赖
├─ .env.example           # 环境变量模板（不含真实密钥）
└─ README.md
```

## 5. 快速开始

### 5.1 前置条件

- Python 3.12；
- `uv`（用于管理虚拟环境依赖）；
- 本地 Qdrant 二进制（放在 `tools/qdrant/`，用 `scripts/qdrant.ps1` 启停）；
- 可用的 LLM 与 Embedding API Key（默认示例为 DeepSeek + BAAI/bge-m3）。

### 5.2 一键启动（Windows）

```powershell
.\start.bat
```

首次运行会：

1. 检查 `.env`，缺失时从 `.env.example` 复制并提示填写；
2. 检查 `.venv`，缺失时创建并安装 `requirements.txt`；
3. 启动本地 Qdrant；
4. 启动 FastAPI；
5. 等待 `/health` 就绪后打开浏览器。

代码改动后强制重启 FastAPI：

```powershell
.\start.bat -Restart
```

### 5.3 手动启动

**启动 Qdrant**

```powershell
.\scripts\qdrant.ps1 start
.\scripts\qdrant.ps1 status
# 停止：.\scripts\qdrant.ps1 stop
```

REST 端口 `6333`，gRPC 端口 `6334`，数据目录 `tools/qdrant/storage`。

**安装依赖**

```powershell
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
```

需要扫描件 OCR 时，再安装可选依赖：

```powershell
uv pip install --python .\.venv\Scripts\python.exe -r requirements-ocr.txt
```

**配置环境变量**

```powershell
# 仅当 .env 不存在时才复制模板
if (-not (Test-Path .env)) {
    copy .env.example .env
}
# 编辑 .env：填入 LLM_API_KEY、EMBEDDING_API_KEY 等
```

> **不要覆盖已有 `.env`**：`copy .env.example .env` 会把真实密钥替换成占位符。
> 需要新增配置项时，手动对比 `.env.example`，只追加缺少的行。

关键配置：

- `QDRANT_URL=http://127.0.0.1:6333`（Windows 下不要用 `localhost`，避免 IPv6 回退延迟）；
- `LLM_MODEL=deepseek-flash`，`DEEPSEEK_THINKING=disabled`。`EMBEDDING_MODEL=BAAI/bge-m3`，`EMBEDDING_DIM=1024`。
- 集合名为 `{QDRANT_COLLECTION_PREFIX}_chunks`，默认 `rag_chunks`；
- 系统代理环境需要设置 `NO_PROXY=127.0.0.1,localhost,::1`，否则 httpx 访问本机 Qdrant 可能走代理返回 502。

**启动 FastAPI**

```powershell
.\scripts\restart.ps1 -SkipQdrant
```

脚本会停止旧 uvicorn、启动新进程、等待 `/health` 的 `agent_ready=true`，日志写入 `tools/uvicorn.out.log` 与 `tools/uvicorn.err.log`。

启动后访问：

- 控制台：<http://127.0.0.1:8000/>
- 健康检查：<http://127.0.0.1:8000/health>
- Swagger（开发和测试环境） <http://127.0.0.1:8000/docs>
- SSE 调试页（开发和测试环境） <http://127.0.0.1:8000/demo>

> 控制台必须通过 FastAPI 访问，不能直接双击 `index.html`（`file://` 无法调用同源 API）。

### 5.4 默认账号

开发环境内置账号：

| 用户名 | 密码 | 角色 | 部门 |
|---|---|---|---|
| `admin_user` | `admin123` | 管理员 | 可切换任意部门 |
| `hr_user` | `hr123456` | 员工 | `hr_dept` |

首次建库时，非生产环境还会写入 `legal_user`、`purchase_user`、`attendance_user` 等测试员工；管理员可在控制台「用户管理」中增删员工账号。

> 这些是开发测试账号。`APP_ENV=prod` 时，默认 JWT 密钥或默认测试密码会导致服务拒绝启动；上线前必须通过 `.env` 替换。

## 6. 配置说明

以下数值采用 [.env.example](.env.example) 模板。系统环境变量优先于 `.env`，未设置时使用 [Settings](app/config.py) 的代码默认值。服务进程启动时加载配置，修改后需要重启 FastAPI。

### 6.1 应用与 Qdrant

| 变量 | 默认值 | 说明 |
|---|---|---|
| `APP_ENV` | `dev` | `dev` / `test` / `prod` |
| `DEBUG` | `true` | 生产环境设为 `false` |
| `QDRANT_URL` | `http://127.0.0.1:6333` | Qdrant REST 地址 |
| `QDRANT_COLLECTION_PREFIX` | `rag` | 集合名为 `{前缀}_chunks` |
| `QDRANT_TIMEOUT` | `30` | Qdrant 请求超时（秒） |

### 6.2 LLM 与 Embedding

| 变量 | 默认值 | 说明 |
|---|---|---|
| `LLM_API_KEY` | 占位符 | LLM 服务密钥 |
| `LLM_BASE_URL` | `https://api.deepseek.com/v1` | OpenAI 兼容地址 |
| `LLM_MODEL` | `deepseek-flash` | 对话模型，请确认账号有相应访问权限 |
| `DEEPSEEK_THINKING` | `disabled` | 仅 DeepSeek 官方接口有效，可设 `auto`、`enabled` 或 `disabled` |
| `LLM_TIMEOUT` | `60` | 模型客户端单次请求超时（秒） |
| `LLM_MAX_TOKENS` | `2048` | 单次生成输出上限 |
| `EMBEDDING_API_KEY` | 占位符 | Embedding 服务密钥 |
| `EMBEDDING_BASE_URL` | `https://api.siliconflow.cn/v1` | Embedding 兼容地址 |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | 向量模型 |
| `EMBEDDING_DIM` | `1024` | 必须匹配模型输出。更换向量模型时请在独立集合重新入库 |
| `EMBEDDING_TIMEOUT` | `60` | 批量向量化单次请求超时（秒），临时错误退避重试 |
| `EMBEDDING_QUERY_TIMEOUT` | `8` | 查询向量化仅请求一次，超时取该值和 `EMBEDDING_TIMEOUT` 的较小值 |

对话、检索和精排分别读取自己的地址与密钥。排查连接时先看 `done.retrieval_runs` 的分支状态，再看 `timing.nodes_ms` 和 `interrupted_node`。若向量已有命中，卡在 `evaluate` 时应检查对话模型接口。[DeepSeek 模型与接口说明](https://api-docs.deepseek.com/zh-cn/) · [思考模式参数](https://api-docs.deepseek.com/guides/thinking_mode/)

### 6.3 RAG / 混合检索

| 变量 | 默认值 | 说明 |
|---|---|---|
| `CHUNK_SIZE` | `200` | 子块最大字符数 |
| `CHUNK_OVERLAP` | `50` | 子块重叠字符数，必须小于 `CHUNK_SIZE` |
| `VECTOR_TOP_K` | `10` | 向量召回数量 |
| `BM25_TOP_K` | `10` | BM25 召回数量 |
| `FINAL_TOP_K` | `5` | 最多选取的父块数，每个父块由排名最高的子块代表，不能大于两路召回之和 |
| `RRF_K` | `60` | RRF 平滑常数 |

### 6.4 上下文治理与对话窗口

| 变量 | 默认值 | 说明 |
|---|---|---|
| `CHAT_TURN_TIMEOUT_SECONDS` | `60` | 单轮对话总超时（秒），超时后返回分层降级回答 |
| `EVALUATE_TIMEOUT_SECONDS` | `12` | 单次相关性评估时限（秒） |
| `CONTEXT_HISTORY_MAX_TURNS` | `6` | 保留原文的最近对话轮数，更早轮次滚动压缩为摘要 |
| `CONTEXT_HISTORY_SUMMARY_MAX_CHARS` | `500` | 历史对话滚动摘要最大字符数 |
| `CONVERSATION_MAX_CHARS` | `6000` | 同一会话累计用户+助手原始字符上限，超过后提醒新开对话 |

### 6.5 Rerank（可选）

| 变量 | 默认值 | 说明 |
|---|---|---|
| `RERANK_API_KEY` | 空 | 留空即禁用精排 |
| `RERANK_BASE_URL` | `https://api.siliconflow.cn/v1` | 实际请求 `{base_url}/rerank` |
| `RERANK_MODEL` | `BAAI/bge-reranker-v2-m3` | 重排模型 |
| `RERANK_TIMEOUT` | `20` | 超时后回退到 RRF |

### 6.6 OCR（可选）

| 变量 | 默认值 | 说明 |
|---|---|---|
| `OCR_MODE` | `auto` | `off` / `auto` / `force` |
| `OCR_ENGINE` | `rapidocr` | 当前支持 RapidOCR |
| `OCR_DPI` | `200` | 扫描页渲染 DPI |
| `OCR_MIN_TEXT_CHARS` | `20` | 低于该字符数且有图片时视为扫描页 |
| `OCR_IMAGE_AREA_RATIO` | `0.5` | 图片主导页的面积阈值 |
| `OCR_IMAGE_MAX_TEXT_CHARS` | `200` | 图片主导页允许的最大文本字符数 |
| `OCR_IMAGE_REGION_MIN_AREA_RATIO` | `0.1` | 文本页中单张图片触发区域 OCR 的面积阈值 |
| `OCR_MIN_CONFIDENCE` | `0.5` | 单行 OCR 最低置信度 |
| `OCR_MAX_PAGES` | `50` | 单文档允许 OCR 的最大页数 |
| `OCR_TIMEOUT_SECONDS` | `300` | 单文档 OCR 时间上限 |

### 6.7 鉴权与 Dify

| 变量 | 默认值 | 说明 |
|---|---|---|
| `JWT_SECRET_KEY` | 开发占位值 | 生产环境必须替换为随机密钥 |
| `JWT_EXPIRE_MINUTES` | `120` | Token 有效期 |
| `AUTH_ADMIN_USERNAME` / `AUTH_ADMIN_PASSWORD` | `admin_user` / `admin123` | 内置管理员 |
| `AUTH_HR_USERNAME` / `AUTH_HR_PASSWORD` | `hr_user` / `hr123456` | 内置员工 |
| `AUTH_HR_DEPT_ID` | `hr_dept` | 内置员工部门，统一转小写 |
| `AUTH_DB_PATH` | `data/users.sqlite` | 账号库路径 |
| `DIFY_API_KEY` | 空 | 留空时 Dify 接口返回 401 |
| `DIFY_ALLOWED_DEPTS` | `[]` | JSON 数组，例 `["hr_dept","法务部"]`。生产环境空数组拒绝全部部门，开发和测试环境空数组不限制部门 |

## 7. API 说明

### 7.1 鉴权

**`POST /api/auth/login`**

`application/x-www-form-urlencoded`：

```text
username=admin_user&password=admin123
```

响应：

```json
{
  "access_token": "eyJ...",
  "token_type": "bearer",
  "expires_in": 7200,
  "username": "admin_user",
  "role": "admin",
  "dept_id": null
}
```

**`GET /api/auth/me`**

请求头 `Authorization: Bearer <token>`，返回当前用户信息，用于刷新页面时校验登录态。

**账号管理（仅管理员）**

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/auth/users` | 列出账号公开信息 |
| `POST` | `/api/auth/users` | 创建员工账号：`username`、`password`、`dept_id` |
| `DELETE` | `/api/auth/users/{username}` | 删除员工账号；内置账号与管理员受保护 |

### 7.2 文档管理（仅管理员）

**`POST /api/docs/upload`**

`multipart/form-data`：

| 字段 | 必填 | 说明 |
|---|---|---|
| `file` | 是 | PDF，最大 50 MB |
| `dept_id` | 是 | 目标部门，统一转小写 |
| `doc_id` | 否 | 文档稳定标识，默认取文件名；同一文档的多个版本必须保持一致 |

响应示例：

```json
{
  "doc_id": "manual_handbook.pdf",
  "dept_id": "hr_dept",
  "filename": "员工手册.pdf",
  "status": "created",
  "message": "文档首次入库：写入 12 个分块",
  "chunk_count": 12,
  "parent_count": 4,
  "written_points": 12,
  "deactivated_points": 0,
  "doc_hash": "c343e3...",
  "ingest_hash": "fa819a...",
  "size_bytes": 255724,
  "elapsed_seconds": 1.64,
  "ocr": {
    "used": true,
    "mode": "auto",
    "engine": "rapidocr",
    "pages_total": 3,
    "pages_text": [1],
    "pages_ocr": [2, 3],
    "pages_region_ocr": [2, 3],
    "pages_blank": [],
    "pages_failed": [],
    "avg_confidence": 0.93,
    "pages": [
      {"page_no": 1, "kind": "text", "text_chars": 1036, "image_count": 0, "ocr_scope": "none"},
      {"page_no": 2, "kind": "text", "text_chars": 71, "image_count": 1, "image_area_ratio": 0.202, "ocr_scope": "images"},
      {"page_no": 3, "kind": "text", "text_chars": 452, "image_count": 1, "image_area_ratio": 0.1323, "ocr_scope": "images"}
    ]
  },
  "warnings": ["第 2、3 页中的图片已通过 OCR 识别"]
}
```

- `status=created`：首次入库；
- `status=updated`：处理结果变化，旧版本已软删除；
- `status=unchanged` 表示入库哈希和有效分块数量均一致，无需重新向量化。
- 上传响应中的 `doc_hash` 是原始文件字节哈希。`ingest_hash` 包含原文件哈希、解析后的 Markdown、页区间、切块参数、向量模型及维度。Qdrant 的 `doc_hash` 和文档列表的 `doc_hash` 存放入库哈希。
- `warnings` 会提示扫描页未识别、OCR 引擎不可用、空白页跳过等情况。

**其他文档接口**

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/docs/departments` | 按部门聚合有效分块数量 |
| `GET` | `/api/docs` | 列出有效版本文档，支持 `dept_id`、`limit` |
| `PATCH` | `/api/docs/{doc_id}/department` | 把当前有效版本迁移到目标部门 |
| `DELETE` | `/api/docs/{doc_id}?dept_id=...` | 硬删除该部门下此文档的所有版本 |

错误码：`400` 参数/解析/切块失败；`401` 未登录或 Token 无效；`403` 非管理员；`404` 文档不存在；`409` 目标部门已存在同名有效文档；`413` 文件过大；`502` Embedding 失败；`503` Embedding 未配置或 Qdrant 不可用。

### 7.3 对话（SSE）

**`POST /api/chat`**

请求头：`Authorization: Bearer <token>`。

```json
{
  "dept_id": "hr_dept",
  "thread_id": "web-123",
  "question": "年假有几天？"
}
```

- 员工：`dept_id` 可省略，填写也会被忽略，服务端强制使用 Token 中的部门；
- 管理员：必须指定 `dept_id`；
- `thread_id` 是客户端会话号，返回时保持原值。服务端派生隔离的检查点主键。同进程同会话的并发提问收到 SSE `error`，不同会话可并行。

一次完整回答的 `done` 示例，使用虚构资料，省略部分计数字段。

```json
{
  "thread_id": "web-123",
  "dept_id": "hr_dept",
  "is_relevant": "YES",
  "retry_count": 0,
  "query_condensed": false,
  "context_usage": {"kept_blocks": 2, "context_tokens": 153, "refused": false},
  "history_summarized_turns": 0,
  "timed_out": false,
  "repeated_query": false,
  "citation_status": "mapped",
  "invalid_citations": [],
  "citations": [{
    "index": 1, "doc_id": "vacation", "filename": "休假规定.pdf", "parent_id": "abc",
    "page_start": 2, "page_end": 2, "indexed_at": "2026-12-01T08:00:00+00:00",
    "excerpt": "每年可休 5 天。", "excerpts": ["每年可休 5 天。"],
    "quote_matched": true, "truncated": false
  }],
  "retrieval_runs": [{
    "vector_hits": 4, "bm25_hits": 3, "fused_hits": 5, "selected": 2,
    "failed_routes": [], "refresh_count": 0, "rerank": "used",
    "vector_ms": 307.0, "bm25_ms": 0.8, "ranking_ms": 163.1, "total_ms": 471.0
  }],
  "timing": {
    "first_answer_ms": 1120.4, "total_ms": 1487.1,
    "nodes_ms": {"retrieve": 472.2, "evaluate": 320.5, "generate": 687.2},
    "interrupted_node": null
  }
}
```

- `is_relevant` 是图的证据判定。先检查 `timed_out` 和 `window_limit_exceeded`，两种降级都不能计作正常拒答。
- `citation_status` 中，`mapped` 表示正文有可映射的编号，`invalid` 表示出现异常编号，`missing` 表示缺少正文引用，`none` 表示拒答或本轮无需核对。`quote_matched` 单独标明该编号下的摘录是否都能在原文找到。`excerpts` 保留多段，`excerpt` 为首段。无确切页码时省略页号。
- `retrieval_runs` 每次进入检索节点追加一项，`refresh_count` 表示发布期间的重读次数。`rerank` 可能为 `used`、`disabled`、`fallback` 或 `skipped`。`timing` 从服务端进入图的事件流计时，含同名节点累计耗时。`first_answer_ms` 统计第一次有正文输出，也可能是拒答或超时提示。客户端网络和浏览器渲染另计。

### 7.4 Dify 外部知识库

**`POST /api/dify/retrieval`**

需配置独立的 `DIFY_API_KEY`，调用时携带 `Authorization: Bearer <key>`。未配置或凭证错误时返回 401。生产环境还需要设置 `DIFY_ALLOWED_DEPTS`，未授权部门返回 403。

请求：

```json
{
  "knowledge_id": "hr_dept",
  "query": "出差住宿标准是多少？",
  "retrieval_setting": {
    "top_k": 5,
    "score_threshold": 0.0
  },
  "metadata_condition": {
    "logical_operator": "and",
    "conditions": [
      {"name": "filename", "comparison_operator": "is", "value": "员工手册.pdf"}
    ]
  }
}
```

响应：

```json
{
  "records": [
    {
      "content": "……",
      "score": 0.7523,
      "title": "员工手册.pdf",
      "metadata": {"dept_id": "hr_dept", "doc_id": "d1", "parent_id": "p1", "filename": "员工手册.pdf", "indexed_at": "", "page_start": 2, "page_end": 2, "chunk_type": "text"}
    }
  ]
}
```

`knowledge_id` 对应小写部门 ID。向量检索在 Top-K 之前同时应用部门、有效版本和可选元数据过滤。`metadata_condition` 最多 20 条，支持 `and` / `or` 组合。字段限 `doc_id`、`filename`、`parent_id`，`is` 传字符串，`in` 传 1 至 50 个字符串。无效字段和操作返回 422。子块余弦分数限制到 `[0, 1]` 后应用 `score_threshold`。此接口直接返回子块，跳过问答图和生成。

### 7.5 健康检查

`GET /health` 返回：

```json
{"status": "ok", "app": "enterprise-rag", "env": "dev", "agent_ready": true}
```

`agent_ready=true` 表示图已初始化。生产环境就绪时只返回 `{"status":"ok","agent_ready":true}`，未就绪返回 503。此端点不探测云模型和 Qdrant 连通性。

## 8. 知识库工作台

访问 FastAPI 的 `/` 打开工作台。登录后直接进入知识库问答，空白对话提供示例问题。按 Enter 发送，按 Shift+Enter 换行。点击顶部的「新对话」可在当前部门重新开始。

- 管理员从侧栏切换部门、上传 PDF、管理文档和员工账号。上传结果显示处理状态和扫描识别提示，文档支持调整所属部门和删除。文档编号与分块数可在对应条目的「详细信息」中查看。
- 员工使用所属部门的知识库提问，管理入口按角色隐藏。
- 手机端优先显示问答，管理工具可折叠，文档和用户列表用卡片呈现。
- 顶部可切换浅色和深色主题，浏览器保存主题选择。刷新页面时工作台校验登录状态，登录失效时返回登录页。
- 点击答案中的编号或用 Enter 打开「核对原文」，查看文件、物理页码范围和检索片段。查看原文依靠索引文本，系统不提供 PDF 下载。
- 页面样式和交互由 `index.html` 提供，开发与运行共用同一个文件。

## 9. 测试与运维脚本

优先使用隔离测试，见 [测试报告与测量口径](docs/RAG_TEST_REPORT.md)。以下命令均不向业务库写入数据。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -X utf8 scripts\benchmark_rag.py --api --requests 100 --concurrency 1 4 8
.\.venv\Scripts\python.exe -X utf8 scripts\ui_smoke.py
.\.venv\Scripts\python.exe -X utf8 scripts\eval_sample.py
```

- `benchmark_rag.py` 使用 [120 道合成题](tests/fixtures/rag_cases.jsonl)、内存 Qdrant 和字频向量。`--api` 启动临时本机 HTTP 服务，使用固定模型输出测量 SSE，省略此参数仅测检索。
- `ui_smoke.py` 在临时浏览器环境中测试桌面和手机视口，用模拟登录与 SSE 数据。可通过 `--browser` 指定 Edge 或 Chromium 可执行文件。
- `eval_sample.py` 默认只准备虚构语料。明确加 `--live` 才向配置的外部模型发送 5 道虚构题及相关片段，产生调用费用。输出在 `data/eval_reports/`。遇到超时停止，可用 `--start` 和 `--limit` 控制范围。
- `eval_local_evidence.py --ocr auto` 使用本机 `data/source_pdfs` 与困难集，统计解析和 BM25 的标注词覆盖，不调用云模型。缺少本机语料时使用上面的合成题。


| 脚本 | 用途 |
|---|---|
| `start.bat` / `start.ps1` | 一键检查环境、启动 Qdrant + FastAPI 并打开控制台 |
| `scripts/restart.ps1` | 重启服务并等待 `/health` 就绪；Qdrant 无改动时加 `-SkipQdrant` |
| `scripts/auth_smoke.py` | 登录、Token、角色权限、部门强制覆盖、`/api/auth/me` |
| `scripts/upload_smoke.py` | 上传 created/unchanged/updated、错误输入、列表、迁移、删除、OCR 诊断字段 |
| `scripts/hybrid_smoke.py` | 检查向量、BM25、RRF、父块去重、Rerank 降级和租户隔离，支持 `--local-only` 离线自检 |
| `scripts/dify_smoke.py` | Dify 检索响应验证。调用脚本前在当前进程环境中提供 `DIFY_API_KEY` |
| `scripts/sse_smoke.py` | SSE 事件、上下文用量与问答结果 |
| `scripts/context_smoke.py` | 无 Token 裁剪、最近 6 轮 + 滚动摘要、6000 字符会话上限、60s 超时分层降级 |
| `scripts/pdf_ocr_diagnose.py` | 单份 PDF 的页级分类、OCR 范围、Markdown 预览 |
| `scripts/eval_retrieval.py` | 读取 JSONL 评测集，对比向量、BM25 和沿用问答父块选取规则的混合检索，输出 Hit、Recall、Precision、MRR、nDCG |
| `scripts/eval_answers.py` | 调用生产 Agent 生成答案，用 LLM 裁判评估准确率、有据回答率、部分回答率、有效引用覆盖率、Faithfulness、幻觉率和完全拒答率 |
| `scripts/eval_image_recall.py` | 图片题：文档命中、图片关键词证据召回与页码命中 |
| `scripts/eval_query_expansion.py` | 对比原始问题、2 条查询扩展、3 条查询扩展的检索指标与延迟 |
| `scripts/normalize_dept_ids.py` | 存量 `dept_id` 统一小写迁移，默认 dry-run |
| `scripts/smoke_test.py` | 核心链路冒烟；**会删除并重建当前前缀集合**，勿在有数据的环境执行 |
| `scripts/list_documents.py` | 查询已入库文档与版本，只读 |

以下命令用于已有服务和业务评测。涉及上传、问答或外部模型的命令应使用已获授权的测试语料和独立集合。

```powershell
.\scripts\restart.ps1 -SkipQdrant
.\.venv\Scripts\python.exe scripts\auth_smoke.py
.\.venv\Scripts\python.exe scripts\upload_smoke.py
.\.venv\Scripts\python.exe scripts\hybrid_smoke.py --local-only
.\.venv\Scripts\python.exe scripts\hybrid_smoke.py --dept-id hr_dept
.\.venv\Scripts\python.exe scripts\dify_smoke.py --knowledge-id hr_dept
.\.venv\Scripts\python.exe scripts\sse_smoke.py --dept-id hr_dept
.\.venv\Scripts\python.exe scripts\context_smoke.py
.\.venv\Scripts\python.exe scripts\pdf_ocr_diagnose.py "C:\path\scan.pdf"
.\.venv\Scripts\python.exe scripts\eval_retrieval.py --dataset data\召回测试集_困难版.jsonl
.\.venv\Scripts\python.exe scripts\eval_answers.py --dataset data\召回测试集_困难版.jsonl
.\.venv\Scripts\python.exe scripts\eval_image_recall.py --dataset data\图片题专用测试集.jsonl
.\.venv\Scripts\python.exe scripts\eval_query_expansion.py --dataset data\召回测试集_困难版.jsonl
```

迁移存量部门数据：

```powershell
# 先预览
.\.venv\Scripts\python.exe scripts\normalize_dept_ids.py
# 确认后执行
.\.venv\Scripts\python.exe scripts\normalize_dept_ids.py --apply
```

迁移后重启 FastAPI，清空内存中的 BM25 缓存。

答案评测按作答时的资料和编号检查正文引用。Faithfulness 和有效引用覆盖率仅在答案含可核验事实时计入平均。对比两个版本时，使用同一份题集、索引快照、模型和评审标准。引用质量的评估参考 [ALCE](https://github.com/princeton-nlp/ALCE)。

## 10. 已知限制与后续优化

1. **部署边界** 适合单实例、单进程。文档写锁、同会话并发保护、部门版本序号和 BM25 缓存都在进程内。多实例、外部写入或进程中断时，Qdrant 多次写入没有共同的事务保证，需核对有效版本。
2. **用户和角色** 管理员拥有全局权限。尚无部门管理员、登录限流、刷新凭证和统一身份接入。SQLite 检查点和全量文档聚合不适合直接扩展到大规模多实例。
3. **文档与证据** 原 PDF 不长期保存。OCR 处理文字，表格结构、曲线、颜色等信息可能丢失。`OCR_LANGUAGES` 不会自动切换 RapidOCR 默认的中英文模型。长章节可能超过供应商上下文上限。
4. **测量边界** 合成集与固定模型用于回归。真实业务准确率需要真实问题、完整语料快照、人工复核与同口径评测。当前自动化测试可在本地运行，未接入远程 CI。

## 11. 安全注意事项

- 生产设置 `APP_ENV=prod`、`DEBUG=false`，替换默认内置密码，`JWT_SECRET_KEY` 使用至少 32 字符的随机值。使用独立生产账号库，避免遗留开发测试账号。`.env`、业务资料、会话与评测报告不提交。
- 生产关闭 Swagger、ReDoc、OpenAPI 和 `/demo`。`/` 提供静态登录界面。业务接口依靠服务端权限判断，外网接入前应配置受控网关和流量限制。
- 使用云端 Embedding、精排、对话、评测或追踪时，先确认允许发送哪些问题、文档片段和历史。日常开发优先选用虚构资料。
- `DELETE /api/docs/{doc_id}` 会删除指定部门下该文档的所有索引版本。`scripts/smoke_test.py` 会重建集合。在独立测试集合中验证此类操作。

## 12. 优化路线

已完成项、待办项、当前指标基线和建议执行顺序见 [OPTIMIZATION.md](OPTIMIZATION.md)。

## 13. 发布到 GitHub

仓库已通过 `.gitignore` 排除真实密钥、虚拟环境、Qdrant 二进制/数据、账号库、会话检查点、临时文件和日志。提交前建议检查：

```powershell
git status --short
git check-ignore -v .env tools\qdrant\qdrant.exe data\agent_checkpoints.sqlite data\users.sqlite
git grep --cached -n -E "sk-[A-Za-z0-9_-]{16,}"
```

`git grep` 只应命中 `.env.example` 和 README 中的占位符；如果命中真实密钥，先停止提交并轮换密钥。

首次推送：

```powershell
git init -b main
git add .
git commit -m "feat: 企业级多租户 RAG 知识库问答系统"
git remote add origin https://github.com/<你的用户名>/<仓库名>.git
git push -u origin main
```

`tools/qdrant/`、`.venv/`、`data/`、`tmp/` 和 `*.log` 不应提交。
