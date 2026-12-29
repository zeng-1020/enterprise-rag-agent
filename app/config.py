"""全局配置模块。

职责：
1. 使用 pydantic-settings 从环境变量 / `.env` 文件加载配置；
2. 对所有配置项做类型校验，避免程序运行到一半才发现参数错误；
3. 对外暴露单例 `settings`，供其他模块直接导入使用。

加载优先级（从高到低）：
    真实环境变量  >  `.env` 文件  >  代码中的默认值

安全约定：
- 所有密钥统一使用 `SecretStr` 类型，打印配置时不会泄露明文；
- `.env` 文件禁止提交到 Git，仅提交 `.env.example` 作为模板。
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.tenant import normalize_dept_id

# 开发环境默认值；生产环境启动时会被显式拒绝（见 _validate_production_security）
_DEFAULT_JWT_SECRET = "dev-only-insecure-secret-change-me"
_DEFAULT_ADMIN_PASSWORD = "admin123"
_DEFAULT_HR_PASSWORD = "hr123456"


class Settings(BaseSettings):
    """应用全局配置。

    字段名会自动映射到同名环境变量（大小写不敏感），
    例如 `qdrant_url` 对应环境变量 `QDRANT_URL`。
    """

    # ------------------------------------------------------------------
    # pydantic-settings 行为配置
    # ------------------------------------------------------------------
    model_config = SettingsConfigDict(
        env_file=".env",           # 从项目根目录的 .env 文件读取配置
        env_file_encoding="utf-8", # .env 文件编码，避免中文注释乱码
        case_sensitive=False,      # 环境变量名大小写不敏感（QDRANT_URL == qdrant_url）
        extra="ignore",            # .env 中存在未声明的变量时忽略，不报错
    )

    # ------------------------------------------------------------------
    # 一、应用基础配置
    # ------------------------------------------------------------------
    app_name: str = Field(
        default="enterprise-rag",
        description="服务名称，用于日志标识、OpenAPI 文档标题和监控指标前缀",
    )
    app_env: Literal["dev", "test", "prod"] = Field(
        default="dev",
        description="运行环境：dev=开发环境，test=测试环境，prod=生产环境",
    )
    debug: bool = Field(
        default=False,
        description="是否开启调试模式；生产环境必须为 false，避免泄露异常堆栈",
    )
    log_level: str = Field(
        default="INFO",
        description="日志级别：DEBUG / INFO / WARNING / ERROR",
    )

    # ------------------------------------------------------------------
    # 二、多租户相关配置
    # ------------------------------------------------------------------
    qdrant_collection_prefix: str = Field(
        default="rag",
        description=(
            "Qdrant 集合命名前缀。多租户共用一个集合，"
            "集合名默认为 {前缀}_chunks，通过 payload 中的 dept_id 强制过滤实现隔离"
        ),
    )

    # ------------------------------------------------------------------
    # 三、Qdrant 向量数据库配置
    # ------------------------------------------------------------------
    qdrant_url: str = Field(
        default="http://127.0.0.1:6333",
        description=(
            "Qdrant 服务地址；本地默认暴露 6333 端口。"
            "Windows 下建议用 127.0.0.1 而非 localhost："
            "localhost 会优先解析到 IPv6 ::1，Qdrant 仅监听 IPv4，"
            "每次请求都要等待约 2 秒的连接回退"
        ),
    )
    qdrant_api_key: SecretStr | None = Field(
        default=None,
        description="Qdrant 访问密钥；本地开发可不填，Qdrant Cloud 或开启了鉴权的集群必须填写",
    )
    qdrant_timeout: float = Field(
        default=30.0,
        description="Qdrant 请求超时时间（秒），大批量写入时可适当调大",
    )
    qdrant_prefer_grpc: bool = Field(
        default=False,
        description="是否优先使用 gRPC 协议通信；高并发场景可开启以获得更低延迟",
    )

    # ------------------------------------------------------------------
    # 四、大语言模型（LLM）配置
    # 统一采用 OpenAI 兼容协议，可无缝切换 DeepSeek / 通义千问 / 智谱 / OpenAI 等
    # ------------------------------------------------------------------
    llm_api_key: SecretStr = Field(
        default=SecretStr(""),
        description="LLM 服务的 API Key；留空时调用模型会抛出明确的配置异常",
    )
    llm_base_url: str = Field(
        default="https://api.openai.com/v1",
        description="LLM 服务的 OpenAI 兼容接口地址（通常以 /v1 结尾）",
    )
    llm_model: str = Field(
        default="gpt-4o-mini",
        description="对话模型名称，需与所接入服务商提供的模型标识完全一致",
    )
    deepseek_thinking: Literal["auto", "enabled", "disabled"] = Field(
        default="auto",
        description="仅适用于 DeepSeek 官方接口。auto 使用供应商默认模式",
    )
    llm_temperature: float = Field(
        default=0.1,
        description="采样温度：RAG 问答建议使用 0~0.3，降低随机性、提高事实一致性",
    )
    llm_max_tokens: int = Field(
        default=2048,
        description="单次生成的最大 Token 数，用于控制响应长度和调用成本",
    )
    llm_timeout: float = Field(
        default=60.0,
        description="LLM 请求超时时间（秒），长文本生成场景可适当调大",
    )

    # ------------------------------------------------------------------
    # 五、Embedding 向量化模型配置
    # 可与 LLM 使用不同的服务商和密钥，因此单独配置
    # ------------------------------------------------------------------
    embedding_api_key: SecretStr = Field(
        default=SecretStr(""),
        description="Embedding 服务的 API Key；留空时写入/检索文档会抛出明确的配置异常",
    )
    embedding_base_url: str = Field(
        default="https://api.openai.com/v1",
        description="Embedding 服务的 OpenAI 兼容接口地址（通常以 /v1 结尾）",
    )
    embedding_model: str = Field(
        default="text-embedding-3-small",
        description="向量化模型名称，需与所接入服务商提供的模型标识一致",
    )
    embedding_dim: int = Field(
        default=1024,
        description=(
            "向量维度，必须与云端模型实际输出维度一致（当前模型为 1024 维）；"
            "创建 Qdrant 集合时使用该值，且同一集合内不可变更"
        ),
    )
    embedding_batch_size: int = Field(
        default=64,
        description="调用 Embedding 接口时每批处理的文本条数，用于平衡吞吐与请求大小限制",
    )
    embedding_timeout: float = Field(
        default=60.0,
        gt=0,
        description="Embedding 请求超时上限（秒）",
    )
    embedding_query_timeout: float = Field(
        default=8.0,
        gt=0,
        description="查询向量化的单次请求超时（秒），最多使用 EMBEDDING_TIMEOUT",
    )

    # ------------------------------------------------------------------
    # 六、RAG 链路参数
    # ------------------------------------------------------------------
    chunk_size: int = Field(
        default=200,
        ge=1,
        description="文档切分后的单块最大字符数；过大会稀释语义，过小会丢失上下文",
    )
    chunk_overlap: int = Field(
        default=50,
        ge=0,
        description="相邻文本块的重叠字符数，用于避免关键信息被切断在块边界",
    )
    vector_top_k: int = Field(
        default=10,
        ge=1, le=100,
        description="向量检索阶段召回的候选子块数量",
    )
    bm25_top_k: int = Field(
        default=10,
        ge=1, le=100,
        description="BM25 关键词检索阶段召回的候选子块数量",
    )
    final_top_k: int = Field(
        default=5,
        ge=1,
        description="融合和重排后可进入 LLM 上下文窗口的不同父块数量上限",
    )
    rrf_k: int = Field(
        default=60,
        ge=1,
        description="RRF（倒数排名融合）算法中的平滑常数 k，值越大各排名差距越平缓",
    )

    # ------------------------------------------------------------------
    # 七、上下文治理与对话窗口配置
    # ------------------------------------------------------------------
    chat_turn_timeout_seconds: float = Field(
        default=60.0,
        ge=1.0,
        le=600.0,
        description=(
            "单轮对话超时时间（秒）。整轮执行（含补全、检索、评估、改写、生成）"
            "超过该时长后中止并返回分层降级回答"
        ),
    )
    evaluate_timeout_seconds: float = Field(
        default=12.0,
        gt=0,
        le=600.0,
        description="单次相关性判断的超时上限（秒），同时受整轮剩余时间约束",
    )
    context_history_max_turns: int = Field(
        default=6,
        ge=1,
        le=20,
        description=(
            "保留原文的最近对话轮数（一问一答算一轮）。"
            "更早的轮次会滚动压缩为摘要，摘要与最近若干轮原文一起用于检索补全和答案生成"
        ),
    )
    context_history_summary_max_chars: int = Field(
        default=500,
        ge=100,
        le=4000,
        description="历史对话滚动摘要的最大字符数，超出后截断",
    )
    conversation_max_chars: int = Field(
        default=6000,
        ge=100,
        description=(
            "同一会话（thread_id）内所有用户提问与助手回答的原始字符累计上限。"
            "本轮提交后超过该上限时拒绝执行，并提醒用户新开一轮对话"
        ),
    )

    # ------------------------------------------------------------------
    # 八、Rerank 精排配置
    # ------------------------------------------------------------------
    rerank_api_key: SecretStr | None = Field(
        default=None,
        description=(
            "Rerank 服务 API Key；留空表示禁用精排，"
            "混合检索直接使用 RRF 融合后的顺序"
        ),
    )
    rerank_base_url: str = Field(
        default="https://api.siliconflow.cn/v1",
        description=(
            "Rerank 服务根地址，实际请求 {base_url}/rerank。"
            "示例：SiliconFlow https://api.siliconflow.cn/v1；"
            "Jina https://api.jina.ai/v1；Cohere https://api.cohere.com/v2"
        ),
    )
    rerank_model: str = Field(
        default="BAAI/bge-reranker-v2-m3",
        description="重排模型名称，需与服务商提供的模型标识完全一致",
    )
    rerank_timeout: float = Field(
        default=20.0,
        ge=1.0,
        le=120.0,
        description="Rerank 请求超时时间（秒）；失败或超时自动回退到 RRF 排序",
    )

    # ------------------------------------------------------------------
    # 九、Dify 适配配置
    # ------------------------------------------------------------------
    dify_api_key: SecretStr | None = Field(
        default=None,
        description=(
            "Dify 外部知识库接口（/api/dify/retrieval）的访问密钥；"
            "配置后 Dify 必须发送 Authorization: Bearer <key>。"
            "留空时拒绝 Dify 请求"
        ),
    )
    dify_allowed_depts: list[str] = Field(
        default_factory=list,
        description="允许 Dify 调用的部门列表。生产环境必须显式授权，空列表拒绝所有部门",
    )

    @field_validator("dify_allowed_depts")
    @classmethod
    def _normalize_dify_depts(cls, values: list[str]) -> list[str]:
        return [normalize_dept_id(value) for value in values]

    # ------------------------------------------------------------------
    # 十、OCR 配置（扫描件识别；P0 页级诊断始终执行，OCR 按模式开关）
    # ------------------------------------------------------------------
    ocr_mode: Literal["off", "auto", "force"] = Field(
        default="auto",
        description=(
            "扫描件 OCR 模式：off=关闭（仅诊断不识别），"
            "auto=仅对无文本层的扫描页识别，force=对所有含图片的页面重新识别"
        ),
    )
    ocr_engine: str = Field(
        default="rapidocr",
        description="OCR 引擎标识；当前仅支持 rapidocr（rapidocr-onnxruntime）",
    )
    ocr_languages: str = Field(
        default="ch,en",
        description="OCR 识别语言，逗号分隔；rapidocr 默认模型为中文 + 英文",
    )
    ocr_dpi: int = Field(
        default=200,
        ge=72,
        le=600,
        description="扫描页渲染为图片时的 DPI，越高越清晰但越慢、越占内存",
    )
    ocr_min_text_chars: int = Field(
        default=20,
        ge=1,
        description="页面字符数少于该值且含图片时判定为扫描页，进入 OCR",
    )
    ocr_image_area_ratio: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description=(
            "页面图片覆盖面积比例达到该值时，即使有少量文本（如页眉/页脚），"
            "也判定为图片主导页并进入 OCR"
        ),
    )
    ocr_image_max_text_chars: int = Field(
        default=200,
        ge=1,
        description=(
            "图片主导页允许的最大文本字符数；页面文本超过该值时视为正常文本页，"
            "避免对图文混排的数字文档重复 OCR"
        ),
    )
    ocr_image_region_min_area_ratio: float = Field(
        default=0.1,
        ge=0.0,
        le=1.0,
        description=(
            "文本页中单张图片的覆盖面积达到页面面积的该比例时，"
            "只对该图片区域做 OCR，并把结果追加到页面文本；"
            "用于识别数字文档中嵌入的截图、表格图片和图表文字"
        ),
    )
    ocr_min_confidence: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="OCR 单行文本的最低置信度，低于该值的识别结果被丢弃",
    )
    ocr_max_pages: int = Field(
        default=50,
        ge=1,
        description="单次上传允许 OCR 的扫描页数上限，超过则拒绝并提示拆分",
    )
    ocr_timeout_seconds: float = Field(
        default=300.0,
        ge=10.0,
        description="单文档 OCR 总时长上限（秒，尽力而为的软性限制）",
    )

    # ------------------------------------------------------------------
    # 十一、JWT 登录鉴权与账号库
    # 说明：账号保存在 SQLite 用户库中；内置管理员/员工账号由环境变量配置，
    # 开发环境首次建库时额外写入测试员工，管理员可通过接口增删员工。
    # 生产环境建议进一步接入 Argon2id/bcrypt、刷新令牌与注销黑名单。
    # ------------------------------------------------------------------
    jwt_secret_key: SecretStr = Field(
        default=SecretStr(_DEFAULT_JWT_SECRET),
        description=(
            "JWT 签名密钥，必须使用足够长的随机字符串；"
            "生产环境（APP_ENV=prod）禁止使用默认值"
        ),
    )
    jwt_algorithm: Literal["HS256", "HS384", "HS512"] = Field(
        default="HS256",
        description="JWT 签名算法；对称密钥场景使用 HS256 即可",
    )
    jwt_expire_minutes: int = Field(
        default=120,
        ge=1,
        le=1440,
        description="Token 有效期（分钟），默认 2 小时",
    )
    auth_admin_username: str = Field(
        default="admin_user",
        description="内置管理员测试账号的用户名",
    )
    auth_admin_password: SecretStr = Field(
        default=SecretStr(_DEFAULT_ADMIN_PASSWORD),
        description="内置管理员测试账号的密码；生产环境必须修改",
    )
    auth_hr_username: str = Field(
        default="hr_user",
        description="内置员工测试账号的用户名",
    )
    auth_hr_password: SecretStr = Field(
        default=SecretStr(_DEFAULT_HR_PASSWORD),
        description="内置员工测试账号的密码；生产环境必须修改",
    )
    auth_hr_dept_id: str = Field(
        default="hr_dept",
        description="内置员工测试账号所属部门，登录后写入 JWT",
    )
    auth_db_path: str = Field(
        default="data/users.sqlite",
        description=(
            "用户账号库（SQLite）路径；相对路径按项目根目录解析。"
            "首次启动会自动建表并写入内置账号，"
            "管理员可通过 /api/auth/users 接口增删员工账号"
        ),
    )

    # ------------------------------------------------------------------
    # 十二、校验逻辑
    # ------------------------------------------------------------------
    @field_validator(
        "qdrant_url", "llm_base_url", "embedding_base_url", "rerank_base_url"
    )
    @classmethod
    def _normalize_url(cls, value: str) -> str:
        """去掉 URL 末尾多余的斜杠，避免拼接路径时出现双斜杠。"""
        return value.strip().rstrip("/")

    @field_validator("auth_hr_dept_id")
    @classmethod
    def _normalize_dept_id(cls, value: str) -> str:
        """部门 ID 统一小写，避免与知识库中的小写 dept_id 不一致。"""
        return normalize_dept_id(value, field="AUTH_HR_DEPT_ID")

    @field_validator("auth_admin_username", "auth_hr_username")
    @classmethod
    def _normalize_username(cls, value: str) -> str:
        """内置账号用户名统一去空白并转小写。"""
        normalized = value.strip().lower()
        if not normalized:
            raise ValueError("内置账号用户名不能为空")
        return normalized

    @field_validator("auth_db_path")
    @classmethod
    def _normalize_auth_db_path(cls, value: str) -> str:
        """用户库路径不能为空。"""
        normalized = value.strip()
        if not normalized:
            raise ValueError("AUTH_DB_PATH 不能为空")
        return normalized

    @field_validator("log_level")
    @classmethod
    def _normalize_log_level(cls, value: str) -> str:
        """将日志级别统一转为大写，兼容 info / INFO 等写法。"""
        level = value.strip().upper()
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if level not in allowed:
            raise ValueError(f"LOG_LEVEL 必须是 {allowed} 之一，当前值：{value}")
        return level

    @model_validator(mode="after")
    def _validate_rag_params(self) -> "Settings":
        """跨字段校验，确保 RAG 参数组合在业务上成立。"""
        # 重叠长度必须小于块大小，否则切分会陷入死循环或产生异常块
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP 必须小于 CHUNK_SIZE")
        # 最终召回数不能超过两路召回候选数之和，否则配置没有实际意义
        if self.final_top_k > self.vector_top_k + self.bm25_top_k:
            raise ValueError(
                "FINAL_TOP_K 不能大于 VECTOR_TOP_K 与 BM25_TOP_K 之和"
            )
        return self

    @model_validator(mode="after")
    def _validate_security(self) -> "Settings":
        """校验鉴权配置；生产环境禁止使用开发默认密钥与测试密码。"""
        secret = self.jwt_secret_key.get_secret_value().strip()
        if not secret:
            raise ValueError("JWT_SECRET_KEY 不能为空")

        admin_username = self.auth_admin_username.strip()
        hr_username = self.auth_hr_username.strip()
        if not admin_username or not hr_username:
            raise ValueError("内置测试账号的用户名不能为空")
        if admin_username == hr_username:
            raise ValueError("内置管理员与员工账号的用户名不能相同")
        if not self.auth_admin_password.get_secret_value():
            raise ValueError("AUTH_ADMIN_PASSWORD 不能为空")
        if not self.auth_hr_password.get_secret_value():
            raise ValueError("AUTH_HR_PASSWORD 不能为空")
        if not self.auth_hr_dept_id.strip():
            raise ValueError("AUTH_HR_DEPT_ID 不能为空")

        if self.app_env == "prod":
            if self.debug:
                raise ValueError("生产环境必须关闭 DEBUG")
            if secret == _DEFAULT_JWT_SECRET:
                raise ValueError(
                    "生产环境必须设置 JWT_SECRET_KEY，禁止使用开发默认值"
                )
            if len(secret) < 32:
                raise ValueError("生产环境的 JWT_SECRET_KEY 至少需要 32 个字符")
            if (
                self.auth_admin_password.get_secret_value()
                == _DEFAULT_ADMIN_PASSWORD
                or self.auth_hr_password.get_secret_value()
                == _DEFAULT_HR_PASSWORD
            ):
                raise ValueError("生产环境必须修改内置测试账号密码")
        return self

    # ------------------------------------------------------------------
    # 十二、便捷属性：供业务代码做启动前检查
    # ------------------------------------------------------------------
    @property
    def llm_configured(self) -> bool:
        """LLM 是否已完成必要配置（密钥非空）。"""
        return bool(self.llm_api_key.get_secret_value().strip())

    @property
    def embedding_configured(self) -> bool:
        """Embedding 模型是否已完成必要配置（密钥非空）。"""
        return bool(self.embedding_api_key.get_secret_value().strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """获取配置单例。

    使用 lru_cache 保证进程内只解析一次 .env，
    避免在高频请求路径上反复读取磁盘文件。
    """
    return Settings()


# 模块级单例，业务代码可直接 `from app.config import settings` 使用
settings = get_settings()
