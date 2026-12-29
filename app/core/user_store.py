"""基于 SQLite 的用户账号存储。

职责：
1. 管理登录账号（用户名、密码哈希、角色、部门）；
2. 密码使用 PBKDF2-HMAC-SHA256 + 随机盐哈希存储，绝不落库明文；
3. 内置管理员 / 员工账号由环境变量定义，启动时同步（upsert），
   配置变更后重启即可生效；内置账号不允许通过接口删除；
4. 首次创建用户库时（且非生产环境）额外写入几个测试员工账号，
   之后由管理员通过 ``/api/auth/users`` 接口增删。

存储选择：
- 项目已使用 SQLite 保存 LangGraph 检查点，账号库继续使用 SQLite，
  保持单实例部署下的依赖与运维方式一致；
- 用户库与检查点库是独立文件，互不影响；
- 每次操作使用短连接并开启 WAL，支持 FastAPI 线程池中的并发读。

安全约定：
- 密码只以哈希形式保存，接口与日志都不会返回密码或哈希；
- 用户名统一转为小写，避免 ``HR_User`` / ``hr_user`` 产生歧义。
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import re
import secrets
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.config import settings
from app.core.tenant import normalize_dept_id

logger = logging.getLogger(__name__)

# 用户名：3-64 位，以小写字母或数字开头，其余允许点、下划线、短横线
USERNAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{2,63}$")
MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_LENGTH = 128

# PBKDF2 迭代次数；数值写入哈希串，后续调高仍可校验旧密码
_PBKDF2_ITERATIONS = 260_000
_PASSWORD_SCHEME = "pbkdf2_sha256"

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 仅开发/测试环境首次建库时写入的额外员工账号
_DEFAULT_TEST_EMPLOYEES: tuple[dict[str, str], ...] = (
    {"username": "legal_user", "password": "legal123", "dept_id": "法务部"},
    {
        "username": "purchase_user",
        "password": "purchase123",
        "dept_id": "华辰制造-采购",
    },
    {
        "username": "attendance_user",
        "password": "attendance123",
        "dept_id": "考勤休假",
    },
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    username      TEXT PRIMARY KEY,
    password_hash TEXT NOT NULL,
    role          TEXT NOT NULL CHECK (role IN ('admin', 'employee')),
    dept_id       TEXT,
    builtin       INTEGER NOT NULL DEFAULT 0,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

_INIT_LOCK = threading.Lock()
_INITIALIZED: set[str] = set()


class InvalidAccountError(ValueError):
    """账号字段不合法（用户名、密码、部门）。"""


class UserAlreadyExistsError(ValueError):
    """用户名已存在。"""


class UserNotFoundError(LookupError):
    """用户名不存在。"""


class ProtectedUserError(PermissionError):
    """内置账号或管理员账号不允许删除。"""


# ----------------------------------------------------------------------
# 字段校验与密码哈希
# ----------------------------------------------------------------------
def normalize_username(value: object) -> str:
    """校验并规范化用户名（去空白、转小写）。"""
    if not isinstance(value, str):
        raise InvalidAccountError(
            f"用户名必须是字符串，实际类型：{type(value).__name__}"
        )

    normalized = value.strip().lower()
    if not normalized:
        raise InvalidAccountError("用户名不能为空")
    if not USERNAME_PATTERN.fullmatch(normalized):
        raise InvalidAccountError(
            "用户名需为 3-64 位小写字母、数字、点、下划线或短横线，"
            "且以字母或数字开头"
        )
    return normalized


def validate_password(value: object) -> str:
    """校验密码长度；密码本身不做裁剪，空格也是有效字符。"""
    if not isinstance(value, str):
        raise InvalidAccountError(
            f"密码必须是字符串，实际类型：{type(value).__name__}"
        )
    if len(value) < MIN_PASSWORD_LENGTH:
        raise InvalidAccountError(f"密码至少需要 {MIN_PASSWORD_LENGTH} 位")
    if len(value) > MAX_PASSWORD_LENGTH:
        raise InvalidAccountError(f"密码长度不能超过 {MAX_PASSWORD_LENGTH} 位")
    return value


def _b64encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii")


def _b64decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value.encode("ascii"))


def hash_password(password: str) -> str:
    """生成 ``pbkdf2_sha256$迭代次数$盐$哈希`` 格式的密码串。"""
    validated = validate_password(password)
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        validated.encode("utf-8"),
        salt,
        _PBKDF2_ITERATIONS,
    )
    return (
        f"{_PASSWORD_SCHEME}${_PBKDF2_ITERATIONS}"
        f"${_b64encode(salt)}${_b64encode(digest)}"
    )


def verify_password(password: str, encoded: str) -> bool:
    """常量时间校验密码；哈希串损坏或算法不支持时返回 False。"""
    try:
        scheme, iterations_text, salt_text, digest_text = encoded.split("$", 3)
        if scheme != _PASSWORD_SCHEME:
            return False
        iterations = int(iterations_text)
        if iterations <= 0:
            return False
        salt = _b64decode(salt_text)
        expected = _b64decode(digest_text)
    except (AttributeError, TypeError, ValueError):
        return False

    actual = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        iterations,
    )
    return hmac.compare_digest(actual, expected)


@lru_cache(maxsize=1)
def _dummy_password_hash() -> str:
    """用户不存在时也执行一次同成本的哈希校验，降低用户名枚举风险。"""
    return hash_password("invalid-password-placeholder")


# ----------------------------------------------------------------------
# 数据库连接与初始化
# ----------------------------------------------------------------------
def _db_path() -> Path:
    """解析用户库路径；相对路径统一相对于项目根目录。"""
    configured = Path(settings.auth_db_path).expanduser()
    if not configured.is_absolute():
        configured = _PROJECT_ROOT / configured
    return configured


@contextmanager
def _open_db() -> Iterator[sqlite3.Connection]:
    """打开短连接，正常退出提交、异常回滚，最后关闭。"""
    path = _db_path()
    path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(str(path), timeout=5.0)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA busy_timeout = 5000")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _now() -> str:
    # 创建时间参与账号身份识别，同一秒内删号重建也应产生不同的身份。
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _upsert_builtin(
    connection: sqlite3.Connection,
    *,
    username: str,
    password: str,
    role: str,
    dept_id: str | None,
) -> None:
    """写入/更新内置账号；密码与部门以环境变量为准。"""
    now = _now()
    connection.execute(
        """
        INSERT INTO users (
            username, password_hash, role, dept_id, builtin, created_at, updated_at
        )
        VALUES (?, ?, ?, ?, 1, ?, ?)
        ON CONFLICT(username) DO UPDATE SET
            password_hash = excluded.password_hash,
            role          = excluded.role,
            dept_id       = excluded.dept_id,
            builtin       = 1,
            updated_at    = excluded.updated_at
        """,
        (
            username,
            hash_password(password),
            role,
            dept_id,
            now,
            now,
        ),
    )


def _seed_extra_employees(connection: sqlite3.Connection) -> None:
    """首次建库时写入额外测试账号；生产环境跳过。"""
    if settings.app_env == "prod":
        logger.info("生产环境跳过额外测试账号初始化")
        return

    now = _now()
    for account in _DEFAULT_TEST_EMPLOYEES:
        username = normalize_username(account["username"])
        dept_id = normalize_dept_id(account["dept_id"])
        cursor = connection.execute(
            """
            INSERT OR IGNORE INTO users (
                username, password_hash, role, dept_id, builtin,
                created_at, updated_at
            )
            VALUES (?, ?, 'employee', ?, 0, ?, ?)
            """,
            (
                username,
                hash_password(account["password"]),
                dept_id,
                now,
                now,
            ),
        )
        if cursor.rowcount:
            logger.info("已初始化测试员工账号：%s（部门=%s）", username, dept_id)


def _initialize(path: Path) -> None:
    with _open_db() as connection:
        connection.execute("PRAGMA journal_mode = WAL")
        connection.executescript(_SCHEMA)

        _upsert_builtin(
            connection,
            username=normalize_username(settings.auth_admin_username),
            password=settings.auth_admin_password.get_secret_value(),
            role="admin",
            dept_id=None,
        )
        _upsert_builtin(
            connection,
            username=normalize_username(settings.auth_hr_username),
            password=settings.auth_hr_password.get_secret_value(),
            role="employee",
            dept_id=normalize_dept_id(
                settings.auth_hr_dept_id,
                field="AUTH_HR_DEPT_ID",
            ),
        )

        seeded = connection.execute(
            "SELECT 1 FROM meta WHERE key = 'seed_version'"
        ).fetchone()
        if seeded is None:
            _seed_extra_employees(connection)
            connection.execute(
                "INSERT INTO meta (key, value) VALUES ('seed_version', '1')"
            )

    logger.info("用户库初始化完成：%s", path.resolve())


def init_user_db() -> None:
    """初始化用户库（幂等）；可在应用启动或首次调用时执行。"""
    path = _db_path()
    key = str(path.resolve())
    if key in _INITIALIZED:
        return

    with _INIT_LOCK:
        if key in _INITIALIZED:
            return
        _initialize(path)
        _INITIALIZED.add(key)


# ----------------------------------------------------------------------
# 账号查询与登录校验
# ----------------------------------------------------------------------
_PUBLIC_COLUMNS = (
    "username, role, dept_id, builtin, created_at, updated_at"
)


def get_user(username: str) -> dict[str, Any] | None:
    """按用户名查询（含密码哈希，仅供登录/鉴权内部使用）。"""
    init_user_db()
    try:
        normalized = normalize_username(username)
    except InvalidAccountError:
        return None

    with _open_db() as connection:
        row = connection.execute(
            "SELECT * FROM users WHERE username = ?",
            (normalized,),
        ).fetchone()
    return dict(row) if row is not None else None


def list_users() -> list[dict[str, Any]]:
    """列出所有账号（不含密码哈希），管理员排在最前。"""
    init_user_db()
    with _open_db() as connection:
        rows = connection.execute(
            f"""
            SELECT {_PUBLIC_COLUMNS}
            FROM users
            ORDER BY CASE role WHEN 'admin' THEN 0 ELSE 1 END, username
            """
        ).fetchall()
    return [dict(row) for row in rows]


def authenticate_user(username: str, password: str) -> dict[str, Any] | None:
    """校验用户名密码，成功返回账号记录（含密码哈希）。"""
    record = get_user(username)
    if record is None:
        # 与真实校验保持相同的哈希成本，避免通过响应时间枚举用户名
        verify_password(password, _dummy_password_hash())
        return None

    stored_hash = str(record.get("password_hash") or "")
    if not verify_password(password, stored_hash):
        return None
    return record


# ----------------------------------------------------------------------
# 管理员增删员工账号
# ----------------------------------------------------------------------
def create_employee(
    username: str,
    password: str,
    dept_id: str,
) -> dict[str, Any]:
    """创建员工账号。

    Raises:
        InvalidAccountError: 用户名/密码/部门不合法。
        UserAlreadyExistsError: 用户名已存在。
    """
    init_user_db()
    normalized_username = normalize_username(username)
    validated_password = validate_password(password)
    normalized_dept = normalize_dept_id(dept_id)

    now = _now()
    try:
        with _open_db() as connection:
            connection.execute(
                """
                INSERT INTO users (
                    username, password_hash, role, dept_id, builtin,
                    created_at, updated_at
                )
                VALUES (?, ?, 'employee', ?, 0, ?, ?)
                """,
                (
                    normalized_username,
                    hash_password(validated_password),
                    normalized_dept,
                    now,
                    now,
                ),
            )
            row = connection.execute(
                f"SELECT {_PUBLIC_COLUMNS} FROM users WHERE username = ?",
                (normalized_username,),
            ).fetchone()
    except sqlite3.IntegrityError as exc:
        raise UserAlreadyExistsError(
            f"用户名 {normalized_username} 已存在"
        ) from exc

    return dict(row)


def delete_employee(username: str) -> dict[str, Any]:
    """删除员工账号；管理员与内置账号受保护。

    Raises:
        InvalidAccountError: 用户名格式不合法。
        UserNotFoundError: 账号不存在。
        ProtectedUserError: 账号为管理员或内置账号。
    """
    init_user_db()
    normalized_username = normalize_username(username)

    with _open_db() as connection:
        row = connection.execute(
            f"SELECT {_PUBLIC_COLUMNS} FROM users WHERE username = ?",
            (normalized_username,),
        ).fetchone()
        if row is None:
            raise UserNotFoundError(f"账号 {normalized_username} 不存在")

        record = dict(row)
        if record.get("role") == "admin":
            raise ProtectedUserError("管理员账号不可删除")
        if record.get("builtin"):
            raise ProtectedUserError("内置账号不可删除")

        connection.execute(
            "DELETE FROM users WHERE username = ?",
            (normalized_username,),
        )

    return record


__all__ = [
    "USERNAME_PATTERN",
    "MIN_PASSWORD_LENGTH",
    "MAX_PASSWORD_LENGTH",
    "InvalidAccountError",
    "UserAlreadyExistsError",
    "UserNotFoundError",
    "ProtectedUserError",
    "authenticate_user",
    "create_employee",
    "delete_employee",
    "get_user",
    "hash_password",
    "init_user_db",
    "list_users",
    "normalize_username",
    "validate_password",
    "verify_password",
]
