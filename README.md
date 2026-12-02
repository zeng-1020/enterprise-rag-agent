# 企业级多租户 RAG 知识库问答系统

面向企业内部知识库的 RAG（检索增强生成）问答系统，重点解决三件事：

- **多租户隔离**：同一套 Qdrant 集合按 `dept_id` 强过滤，员工只能检索本人部门；
- **可用的检索质量**：向量检索 + BM25 混合召回、RRF 融合、可选 Rerank 精排；
- **可运维的文档入库**：PDF 解析、Parent-Child 切块、版本控制、扫描件 OCR 与页级诊断。

系统包含 FastAPI 后端、LangGraph Agent、JWT 鉴权、单文件 Web 控制台，以及 Dify 外部知识库适配接口。

## 1. 功能概览

| 能力 | 说明 |
|---|---|
| 多租户 RAG | 单集合 `{QDRANT_COLLECTION_PREFIX}_chunks`，所有检索强制带 `dept_id` 过滤 |
| 登录鉴权 | JWT（HS256）+ OAuth2 表单登录；管理员 / 员工两种角色 |
| 账号管理 | SQLite 账号库，PBKDF2-HMAC-SHA256 密码哈希；管理员可增删员工账号 |
| 租户策略 | 员工部门由 Token 决定，请求体中的 `dept_id` 会被忽略；管理员可切换任意部门 |
| 文档入库 | PDF 上传、解析为 Markdown、Parent-Child 切块、Embedding、Qdrant 版本控制 |
| 扫描件 OCR | RapidOCR 本地识别；支持扫描页整页 OCR 和文本页内嵌图片区域 OCR |
| 混合检索 | 向量召回 + BM25 召回 + RRF 融合；可配置 Rerank 精排 |
| Agent 编排 | `condense → retrieve → evaluate → generate`，检索不相关时自动 `rewrite` 重试 |
| 上下文治理 | Token 预算、整块裁剪、零证据拒答、多轮追问补全 |
| 流式输出 | SSE 推送 `status / answer / done / error` |
| Web 控制台 | 登录、角色化界面、文档管理、用户管理、深浅色主题、文档上传与迁移 |
| Dify 适配 | `POST /api/dify/retrieval`，把 `knowledge_id` 映射为 `dept_id` |
| 运维脚本 | 一键启动、重启、鉴权 / 上传 / 检索 / SSE / OCR 冒烟测试 |

## 2. 技术栈

| 模块 | 选型 |
|---|---|
| 运行时 | Python 3.12，Windows 11 + PowerShell 5.1 |
| Web 框架 | FastAPI + Uvicorn |
| Agent 编排 | LangGraph（异步节点、条件路由、重试） |
| 状态持久化 | AsyncSqliteSaver（按 `thread_id` 保存会话状态） |
| 向量库 | Qdrant（本地 Windows 二进制，单集合 + `dept_id` 过滤） |
| LLM / Embedding | OpenAI 兼容协议（默认 DeepSeek Chat + BAAI/bge-m3，1024 维） |
| 文档解析 | PyMuPDF + pymupdf4llm |
| OCR | RapidOCR（可选依赖，本地 ONNX，CPU 运行） |
| 检索 | Qdrant 向量检索 + 内存 BM25 + RRF；可选云端 Rerank |
| 上下文治理 | tiktoken 计数，失败自动降级为字符启发式估算 |
| 流式输出 | SSE（sse-starlette） |
| 前端 | 单文件 `index.html`，原生 JS + Tailwind Play CDN |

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

- 父块按 Markdown `#` / `##` 标题切分，保留完整章节语义；
- 子块在父块内部按固定长度滑动切分，用于向量检索；
- 命中任意子块后，通过 payload 中的 `parent_text` 回填完整父块；
- 同一 `doc_id` 重复上传且处理结果一致时返回 `unchanged`，不重复写入；
- 内容变化时软删除旧版本中真正消失的分块，历史版本保留用于审计；
- 原始 PDF 解析完成后立即删除，不长期保留。

### 3.2 多租户与鉴权

登录流程：

```text
POST /api/auth/login（application/x-www-form-urlencoded）
  └─ 校验用户名密码（PBKDF2）
       └─ 签发 JWT：sub / role / dept_id / iat / exp
            └─ 前端后续请求携带 Authorization: Bearer <token>
```

租户边界：

- **员工**：JWT 中固定 `dept_id`，对话接口强制使用该部门，请求体里的 `dept_id` 会被忽略；
- **管理员**：JWT 中无固定部门，调用对话接口时必须显式指定 `dept_id`，可切换部门；
- **文档接口**：上传、列表、部门聚合、迁移、删除全部仅限管理员；
- **部门 ID**：所有入口统一 `strip().lower()`，Qdrant 的 keyword 过滤区分大小写，避免 `HR_dept` 与 `hr_dept` 被拆成两个租户。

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
       └─ 可选 Rerank 精排（FINAL_TOP_K）
```

- 任一路召回失败时，另一路仍可兜底；
- `RERANK_API_KEY` 留空即禁用精排，直接使用 RRF 顺序；
- Rerank 网络错误、超时、响应异常都会降级为 RRF，不影响问答可用性。

### 3.5 Agent 流程

```text
condense
  └─ 结合最近几轮对话，把追问补全成可独立检索的查询
       └─ retrieve（按 dept_id 检索）
            └─ evaluate（YES / NO）
                 ├─ YES → generate（预算分配 → 流式生成）
                 └─ NO 且 retry < 2 → rewrite → retrieve
                      └─ 重试耗尽 → abstain（固定拒答文案）→ 结束
```

- 历史对话只用于查询补全，不直接拼进生成上下文；
- 补全失败或问题本身自足时，直接使用原问题；
- 生成阶段只使用检索到的父块，不把历史回答当作事实依据。

### 3.6 上下文治理

生成前按以下顺序扣除固定开销，剩余空间才分配给检索资料：

```text
资料预算 = CONTEXT_MAX_INPUT_TOKENS
         − 系统提示
         − 当前问题
         − LLM_MAX_TOKENS（输出预留）
         − CONTEXT_SAFETY_MARGIN_TOKENS
         − 裁剪提示
```

- 父块要么完整进入上下文，要么整块跳过，不从中间截断；
- 一块资料都放不下时不调用模型，直接返回上下文预算不足的拒答；
- `done` 事件返回 `context_usage`，控制台展示保留块数、Token 用量与裁剪情况；
- 默认 `CONTEXT_MAX_INPUT_TOKENS=10000`、`LLM_MAX_TOKENS=2048`；两者之和必须小于模型实际窗口。

### 3.7 SSE 协议

`POST /api/chat` 返回 `text/event-stream`，每个事件的 `data` 为 JSON：

| 事件 | 说明 |
|---|---|
| `status` | 节点状态，例如 `{"node":"retrieve","message":"正在检索知识库…"}` |
| `answer` | 模型输出增量 `{"delta":"..."}`，前端按序拼接 |
| `done` | 本轮结束，包含 `thread_id`、`dept_id`、`is_relevant`、`retry_count`、`context_usage` 等 |
| `error` | 服务端异常 |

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
│  │  ├─ nodes.py         # condense / retrieve / evaluate / rewrite / generate / abstain
│  │  ├─ context.py       # Token 预算与整块裁剪
│  │  ├─ stream.py        # LangGraph 事件流转 SSE 事件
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
│  ├─ context_smoke.py    # Token 预算与追问补全自检
│  ├─ pdf_ocr_diagnose.py # 单份 PDF 页级诊断 / OCR 预览
│  ├─ eval_retrieval.py   # JSONL 评测集：向量 / BM25 / RRF / Rerank 对比
│  ├─ eval_answers.py     # 答案生成、Faithfulness / 幻觉率评测
│  ├─ eval_image_recall.py # 图片题：文档命中与图片证据召回
│  ├─ eval_query_expansion.py # 1/2/3 条查询扩展对比
│  ├─ normalize_dept_ids.py # 存量 dept_id 小写迁移
│  ├─ smoke_test.py       # 核心链路冒烟（会重建集合）
│  └─ list_documents.py   # 查询已入库文档
├─ tools/qdrant/          # Qdrant 二进制与本地存储（不提交）
├─ data/                  # 会话检查点、账号库（不提交）
├─ tmp/                   # 上传临时目录（不提交）
├─ index.html             # 单文件 Web 控制台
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
- `EMBEDDING_MODEL=BAAI/bge-m3`，`EMBEDDING_DIM=1024`；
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
- Swagger：<http://127.0.0.1:8000/docs>
- SSE 调试页：<http://127.0.0.1:8000/demo>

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

完整配置见 `.env.example`，常用项如下。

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
| `LLM_MODEL` | `deepseek-chat` | 对话模型 |
| `LLM_MAX_TOKENS` | `2048` | 输出预留与最大生成长度 |
| `EMBEDDING_API_KEY` | 占位符 | Embedding 服务密钥 |
| `EMBEDDING_BASE_URL` | `https://api.openai.com/v1` | Embedding 兼容地址 |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | 向量模型 |
| `EMBEDDING_DIM` | `1024` | 必须与模型实际输出维度一致；集合创建后不可修改 |

### 6.3 RAG / 混合检索

| 变量 | 默认值 | 说明 |
|---|---|---|
| `CHUNK_SIZE` | `800` | 子块最大字符数 |
| `CHUNK_OVERLAP` | `120` | 子块重叠字符数，必须小于 `CHUNK_SIZE` |
| `VECTOR_TOP_K` | `10` | 向量召回数量 |
| `BM25_TOP_K` | `10` | BM25 召回数量 |
| `FINAL_TOP_K` | `5` | 最终送入 LLM 的分块数，不能大于两路召回之和 |
| `RRF_K` | `60` | RRF 平滑常数 |

### 6.4 上下文治理

| 变量 | 默认值 | 说明 |
|---|---|---|
| `CONTEXT_MAX_INPUT_TOKENS` | `10000` | 单轮输入预算，必须大于 `LLM_MAX_TOKENS` |
| `CONTEXT_SAFETY_MARGIN_TOKENS` | `64` | 分词差异与模板开销余量 |
| `CONTEXT_HISTORY_MAX_TURNS` | `3` | 查询补全参考的最近对话轮数 |
| `CONTEXT_HISTORY_MAX_CHARS` | `2500` | 查询补全历史文本字符上限 |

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
| `DIFY_API_KEY` | 空 | Dify 检索接口的 Bearer Key；留空表示不校验，仅限本地联调 |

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
- `status=unchanged`：`ingest_hash` 相同，没有重复写入；
- `doc_hash` 是原始文件字节哈希；`ingest_hash` 在存在扫描/图片 OCR 时会额外包含处理后的 Markdown，确保安装或升级 OCR 后能重新入库；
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
- `thread_id` 是 Checkpointer 的状态主键，同一 `thread_id` 会复用会话历史。

`done` 事件示例：

```json
{
  "thread_id": "web-123",
  "dept_id": "hr_dept",
  "is_relevant": "YES",
  "retry_count": 0,
  "query_condensed": true,
  "context_usage": {
    "prompt_tokens": 156,
    "question_tokens": 12,
    "output_reserve_tokens": 2048,
    "safety_margin_tokens": 64,
    "budget_tokens": 7688,
    "used_tokens": 2140,
    "usage_ratio": 0.2784,
    "kept_blocks": 3,
    "dropped_blocks": 1,
    "oversized_blocks": 0,
    "truncated": true,
    "refused": false
  }
}
```

### 7.4 Dify 外部知识库

**`POST /api/dify/retrieval`**

如果配置了 `DIFY_API_KEY`，必须携带 `Authorization: Bearer <key>`；留空时不校验，仅限本地联调。

请求：

```json
{
  "knowledge_id": "hr_dept",
  "query": "出差住宿标准是多少？",
  "retrieval_setting": {
    "top_k": 5,
    "score_threshold": 0.0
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
      "metadata": {"dept_id": "hr_dept"}
    }
  ]
}
```

`knowledge_id` 直接作为 `dept_id` 使用，并统一转小写；`metadata_condition` 目前接受但忽略。

### 7.5 健康检查

`GET /health` 返回：

```json
{"status": "ok", "app": "enterprise-rag", "env": "dev", "agent_ready": true}
```

`agent_ready=true` 表示 Agent 图已初始化完成。

## 8. 前端控制台

控制台是单文件 `index.html`，通过 FastAPI 的 `/` 提供：

- 启动时显示登录框；Token 保存在 `localStorage`，刷新页面通过 `/api/auth/me` 校验；
- 登录成功后按角色渲染界面：
  - 管理员：文档管理、上传、部门切换、新建部门、用户管理；
  - 员工：隐藏文档与上传入口，部门固定为 Token 中的部门；
- 所有受保护请求自动注入 `Authorization`；任意接口返回 401 时中止 SSE 并回到登录框；
- 上传/迁移/删除均有二次确认；上传结果展示分块数、版本状态和 OCR 警告；
- 支持浅色 / 深色主题，主题选择写入 `localStorage`；
- 文档管理支持列表、修改部门和删除；
- 用户管理支持查看账号、创建员工、删除员工（内置管理员与内置员工受保护）；
- 界面沿用“卷宗”视觉：纸张底色、墨色正文、印章红强调，深浅色主题共用一套语义色；
- 桌面宽度为左侧“卷宗室” + 右侧“调阅区”；1024px 以下改为问答区优先、卷宗室下置的可滚动布局；
- 窄屏（≤1023px）文档/用户表格转为字段卡片，手机端两个管理面板铺满屏幕，避免横向滚动；表单、按钮和焦点状态在触屏宽度下加大；
- 支持键盘 Tab/Enter/Escape 操作，空态、加载、错误和焦点状态在深浅色主题下均可见，并尊重 `prefers-reduced-motion`；
- 仍为单文件 + 原生 JS + Tailwind Play CDN，未新增前端框架、构建步骤或外部运行依赖。

## 9. 测试与运维脚本

| 脚本 | 用途 |
|---|---|
| `start.bat` / `start.ps1` | 一键检查环境、启动 Qdrant + FastAPI 并打开控制台 |
| `scripts/restart.ps1` | 重启服务并等待 `/health` 就绪；Qdrant 无改动时加 `-SkipQdrant` |
| `scripts/auth_smoke.py` | 登录、Token、角色权限、部门强制覆盖、`/api/auth/me` |
| `scripts/upload_smoke.py` | 上传 created/unchanged/updated、错误输入、列表、迁移、删除、OCR 诊断字段 |
| `scripts/hybrid_smoke.py` | 向量、BM25、RRF、Rerank 降级与租户隔离 |
| `scripts/dify_smoke.py` | Dify 检索请求/响应契约 |
| `scripts/sse_smoke.py` | SSE 事件、上下文用量与问答结果 |
| `scripts/context_smoke.py` | Token 预算、整块裁剪、零证据拒答、追问补全 |
| `scripts/pdf_ocr_diagnose.py` | 单份 PDF 的页级分类、OCR 范围、Markdown 预览 |
| `scripts/eval_retrieval.py` | 读取 JSONL 评测集，对比向量 / BM25 / RRF / Rerank 的 Hit、Recall、Precision、MRR、nDCG |
| `scripts/eval_answers.py` | 调用生产 Agent 生成答案，用 LLM 裁判评估答案准确率、Faithfulness、幻觉率与拒答率 |
| `scripts/eval_image_recall.py` | 图片题：文档命中、图片关键词证据召回与页码命中 |
| `scripts/eval_query_expansion.py` | 对比原始问题、2 条查询扩展、3 条查询扩展的检索指标与延迟 |
| `scripts/normalize_dept_ids.py` | 存量 `dept_id` 统一小写迁移，默认 dry-run |
| `scripts/smoke_test.py` | 核心链路冒烟；**会删除并重建当前前缀集合**，勿在有数据的环境执行 |
| `scripts/list_documents.py` | 查询已入库文档与版本，只读 |

常用命令：

```powershell
.\scripts\restart.ps1 -SkipQdrant
.\.venv\Scripts\python.exe scripts\auth_smoke.py
.\.venv\Scripts\python.exe scripts\upload_smoke.py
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

## 10. 已知限制与后续优化

1. **`thread_id` 未与登录态绑定**：客户端可以传入任意 `thread_id`，查询补全会读取对应检查点历史。生产环境应从认证上下文派生或命名空间化 `thread_id`，避免跨用户上下文泄露。
2. **鉴权仍是最小实现**：没有刷新令牌、注销黑名单、登录限流、密码重置与 MFA；生产环境建议补充这些能力并接入统一身份提供商。
3. **管理员是全局角色**：管理员可以访问所有部门，没有按部门划分的管理员权限；生产环境如有部门级管理需求，需要增加权限模型。
4. **并发文档操作未串行化**：同一 `doc_id` 的并发上传、迁移、删除可能互相覆盖。Qdrant 没有跨点事务，建议按 `dept_id + doc_id` 加锁。
5. **原始文件不保留**：只保存切块、向量和元数据；如需下载原件、审计或重新解析，应接入对象存储。
6. **Checkpointer 使用 SQLite**：适合单实例；多实例部署应改用 PostgresSaver 等共享存储。
7. **OCR 是本地 CPU 能力**：首次加载模型较慢，扫描页多时上传耗时明显；`OCR_MAX_PAGES`/`OCR_TIMEOUT_SECONDS` 是硬限制。OCR 只提取图片中的文字，不识别图表趋势、照片语义；扫描表格的结构也会丢失。
8. **OCR 语言配置有限**：当前 RapidOCR 适配器使用默认中英文模型，`OCR_LANGUAGES` 目前只是配置项，切换到其他语种需要扩展适配器或模型。
9. **Dify `metadata_condition` 未实现**：接口接受该字段但忽略；`knowledge_id` 等同于 `dept_id`。
10. **`API_PREFIX` / `TENANT_HEADER` 配置暂未生效**：路由实际为 `/api/...`，租户边界由 JWT 与 `dept_id` 承担。
11. **文档列表需要全量聚合**：`GET /api/docs` 遍历有效分块计算文档与分块数，文档量很大时应改为独立元数据表并分页。
12. **测试以脚本为主**：尚未迁移到 pytest / CI；`smoke_test.py` 具有破坏性，执行前确认集合前缀。
13. **部分入口未做生产保护**：`/`、`/demo`、`/docs`、`/health` 当前可直接访问；公网部署前应限制访问或加认证。
14. **Prompt 级防泄漏是尽力而为**：真正的租户边界是 Qdrant 的 `dept_id` 强过滤；提示词加固不能替代数据层隔离。

## 11. 安全注意事项

- `.env` 存放真实密钥，**绝对不能提交到 Git**；`.env.example` 只放占位符。
- 如果真实密钥曾经被提交、分享或推送，仅删除文件不够，应立即到服务商控制台轮换密钥，并清理 Git 历史。
- 生产环境必须修改 `AUTH_ADMIN_PASSWORD`、`AUTH_HR_PASSWORD` 和 `JWT_SECRET_KEY`；`APP_ENV=prod` 会拒绝开发默认值。
- 文档接口仅限管理员；员工对话的 `dept_id` 由 Token 强制决定，不能信任请求体。
- `thread_id` 目前由客户端传入，生产环境必须与认证用户绑定，避免复用他人历史。
- `DELETE /api/docs/{doc_id}` 是硬删除且不可恢复，建议增加操作审计与二次确认。
- 通过 cloudflared / ngrok 等公网隧道暴露服务时，务必设置 `DIFY_API_KEY`，并保护 `/`、`/demo`、`/docs`、`/health`。
- Prompt 中的防泄漏约束是辅助手段；所有检索结果必须继续经过 Qdrant `dept_id` 过滤。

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
