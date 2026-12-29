"""JWT 登录鉴权与账号管理。

职责：
1. ``POST /api/auth/login``：校验用户名密码，签发包含 ``role`` / ``dept_id``
   的 JWT（默认有效期 2 小时）；
2. ``get_current_user``：从 ``Authorization: Bearer <token>`` 解析并校验 JWT，
   供需要登录的接口依赖注入；
3. ``require_admin``：在 ``get_current_user`` 基础上要求管理员角色，
   非管理员在任何业务逻辑执行前直接返回 403；
4. 账号管理（仅管理员）：
   - ``GET /api/auth/users``：列出账号；
   - ``POST /api/auth/users``：创建员工账号；
   - ``DELETE /api/auth/users/{username}``：删除员工账号。

账号存储：
- 持久化在 SQLite（``AUTH_DB_PATH``，默认 ``data/users.sqlite``），
  密码使用 PBKDF2-HMAC-SHA256 + 随机盐哈希保存；
- 内置管理员 / 员工账号由环境变量定义，启动时同步；内置账号不可删除；
- 开发环境首次建库时还会写入若干测试员工账号，之后可自由增删。

安全边界：
- 密码哈希校验使用常量时间比较，用户不存在时也执行同成本校验，
  避免通过响应时间枚举用户名；
- Token 的 ``exp`` 由 PyJWT 自动校验，过期或签名不符统一返回 401；
- 账号被删除、角色或部门被调整后，已签发的旧 Token 会在下一次请求时失效；
- 生产环境建议进一步接入 Argon2id/bcrypt、刷新令牌与注销黑名单。
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

import jwt
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel, Field, SecretStr, field_validator

from app.config import settings
from app.core import user_store
from app.core.tenant import normalize_dept_id
from app.core.user_store import (
    InvalidAccountError,
    ProtectedUserError,
    UserAlreadyExistsError,
    UserNotFoundError,
    normalize_username,
    validate_password,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/auth", tags=["鉴权"])

# Swagger 的 Authorize 按钮会向该地址提交 OAuth2 表单
oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl="/api/auth/login",
    auto_error=False,
    description="登录后获取的 Bearer Token",
)

Role = Literal["admin", "employee"]

# JWT 统一使用该响应头提示客户端应如何认证
_WWW_AUTHENTICATE = {"WWW-Authenticate": "Bearer"}


class CurrentUser(BaseModel):
    """已通过 Token 校验的当前用户。"""

    username: str = Field(description="用户名")
    account_created_at: str = Field(default="", exclude=True)
    role: Role = Field(description="角色：admin / employee")
    dept_id: str | None = Field(
        default=None,
        description="员工所属部门；管理员为 None，可在请求中指定部门",
    )


class TokenResponse(BaseModel):
    """登录成功后的 Token 响应。"""

    access_token: str = Field(description="JWT 访问令牌")
    token_type: str = Field(default="bearer", description="令牌类型")
    expires_in: int = Field(description="有效期（秒）")
    username: str = Field(description="用户名")
    role: Role = Field(description="角色")
    dept_id: str | None = Field(
        default=None,
        description="员工所属部门；管理员为 None",
    )


class UserInfo(BaseModel):
    """账号公开信息；不包含密码哈希。"""

    username: str = Field(description="用户名")
    role: Role = Field(description="角色：admin / employee")
    dept_id: str | None = Field(default=None, description="员工所属部门")
    builtin: bool = Field(default=False, description="是否为内置账号（不可删除）")
    created_at: str | None = Field(default=None, description="创建时间（UTC）")

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "UserInfo":
        return cls(
            username=str(record["username"]),
            role=record["role"],
            dept_id=record.get("dept_id"),
            builtin=bool(record.get("builtin")),
            created_at=record.get("created_at"),
        )


class CreateEmployeeRequest(BaseModel):
    """管理员创建员工账号的请求体。"""

    username: str = Field(
        ...,
        max_length=64,
        description="用户名：3-64 位小写字母、数字、点、下划线或短横线",
    )
    password: SecretStr = Field(
        ...,
        max_length=user_store.MAX_PASSWORD_LENGTH,
        description="密码：至少 8 位",
    )
    dept_id: str = Field(
        ...,
        max_length=128,
        description="员工所属部门；服务端统一转小写",
    )

    @field_validator("username")
    @classmethod
    def _validate_username(cls, value: str) -> str:
        return normalize_username(value)

    @field_validator("password")
    @classmethod
    def _validate_password(cls, value: SecretStr) -> SecretStr:
        validate_password(value.get_secret_value())
        return value

    @field_validator("dept_id")
    @classmethod
    def _validate_dept_id(cls, value: str) -> str:
        return normalize_dept_id(value)


class DeleteUserResponse(BaseModel):
    """删除账号的成功响应。"""

    username: str = Field(description="被删除的用户名")
    message: str = Field(description="结果说明")


def authenticate_user(username: str, password: str) -> dict[str, Any] | None:
    """校验用户名密码，成功时返回账号记录，失败返回 None。

    实际校验由 ``app.core.user_store`` 完成：密码以 PBKDF2 哈希保存，
    用户不存在时也会执行一次同成本比较，避免通过响应时间枚举用户名。
    """
    return user_store.authenticate_user(username, password)


def create_access_token(
    *,
    username: str,
    role: Role,
    dept_id: str | None,
    account_created_at: str,
    expires_minutes: int | None = None,
) -> str:
    """签发 JWT。

    Args:
        username: 写入 ``sub`` 的用户名。
        role: ``admin`` 或 ``employee``。
        dept_id: 员工所属部门；管理员传 None。
        account_created_at: 账号创建时间，区分同名重建账号。
        expires_minutes: 自定义有效期；默认读取 ``JWT_EXPIRE_MINUTES``。
    """
    now = datetime.now(timezone.utc)
    expire = now + timedelta(
        minutes=expires_minutes or settings.jwt_expire_minutes
    )
    payload = {
        "sub": username,
        "account_created_at": account_created_at,
        "role": role,
        "dept_id": dept_id,
        "iat": now,
        "exp": expire,
    }
    return jwt.encode(
        payload,
        settings.jwt_secret_key.get_secret_value(),
        algorithm=settings.jwt_algorithm,
    )


@router.post(
    "/login",
    response_model=TokenResponse,
    summary="登录并获取 JWT",
)
async def login(
    form_data: OAuth2PasswordRequestForm = Depends(),
) -> TokenResponse:
    """校验 OAuth2 表单中的用户名密码并签发 Token。

    请求格式为 ``application/x-www-form-urlencoded``：
    ``username=...&password=...``。Swagger 的 Authorize 按钮使用同一接口。
    """
    username = (form_data.username or "").strip()
    # PBKDF2 校验是 CPU 密集操作，卸载到线程池避免阻塞事件循环
    user = await asyncio.to_thread(
        authenticate_user,
        username,
        form_data.password,
    )

    if user is None:
        # 不区分“用户不存在”和“密码错误”，避免账号枚举
        logger.warning("登录失败：username=%s", username or "<empty>")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="用户名或密码错误",
            headers=_WWW_AUTHENTICATE,
        )

    role = user["role"]
    dept_id = user["dept_id"]
    record_username = str(user.get("username") or username)
    # 账号表由 user_store 维护，角色已通过 CHECK 约束收窄
    assert role in ("admin", "employee")
    token = create_access_token(
        username=record_username,
        role=role,
        dept_id=dept_id,
        account_created_at=user["created_at"],
    )

    logger.info(
        "登录成功：username=%s, role=%s, dept_id=%s",
        record_username,
        role,
        dept_id,
    )
    return TokenResponse(
        access_token=token,
        expires_in=settings.jwt_expire_minutes * 60,
        username=record_username,
        role=role,
        dept_id=dept_id,
    )


def get_current_user(token: str | None = Depends(oauth2_scheme)) -> CurrentUser:
    """解析并校验 Bearer Token，返回当前用户。

    Raises:
        HTTPException: 未携带 Token、Token 过期、签名错误或声明缺失时返回 401。
    """
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="未提供登录凭证",
            headers=_WWW_AUTHENTICATE,
        )

    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret_key.get_secret_value(),
            algorithms=[settings.jwt_algorithm],
            options={"require": ["exp", "iat", "sub", "account_created_at"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="登录已过期，请重新登录",
            headers=_WWW_AUTHENTICATE,
        ) from exc
    except jwt.InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="无效的登录凭证",
            headers=_WWW_AUTHENTICATE,
        ) from exc

    username = payload.get("sub")
    role = payload.get("role")
    dept_id = payload.get("dept_id")

    if (
        not isinstance(username, str)
        or not username.strip()
        or role not in ("admin", "employee")
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="无效的登录凭证",
            headers=_WWW_AUTHENTICATE,
        )

    # 账号被移除、角色或部门被调整后，旧 Token 立即失效
    record = user_store.get_user(username.strip())
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="用户不存在或已被禁用",
            headers=_WWW_AUTHENTICATE,
        )
    if record.get("role") != role or record["created_at"] != payload["account_created_at"]:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="账号权限已变更，请重新登录",
            headers=_WWW_AUTHENTICATE,
        )

    if role == "employee":
        if not isinstance(dept_id, str) or not dept_id.strip():
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="无效的登录凭证",
                headers=_WWW_AUTHENTICATE,
            )
        try:
            normalized_dept = normalize_dept_id(dept_id)
            account_dept = normalize_dept_id(
                str(record.get("dept_id") or ""),
                field="账号部门",
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="无效的登录凭证",
                headers=_WWW_AUTHENTICATE,
            ) from exc

        if normalized_dept != account_dept:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="账号部门已变更，请重新登录",
                headers=_WWW_AUTHENTICATE,
            )
    else:
        # 管理员没有固定部门；Token 中的 dept_id 即使存在也不作为数据边界
        normalized_dept = None

    return CurrentUser(
        username=record["username"],
        account_created_at=record["created_at"],
        role=role,
        dept_id=normalized_dept,
    )


@router.get(
    "/me",
    response_model=CurrentUser,
    summary="获取当前登录用户",
)
async def read_current_user(
    current_user: CurrentUser = Depends(get_current_user),
) -> CurrentUser:
    """返回 Token 对应的用户信息，用于前端刷新页面时校验登录状态。"""
    return current_user


def require_admin(
    current_user: CurrentUser = Depends(get_current_user),
) -> CurrentUser:
    """要求管理员角色；非管理员在进入接口逻辑前直接返回 403。"""
    if current_user.role != "admin":
        logger.warning(
            "拒绝越权访问：username=%s, role=%s",
            current_user.username,
            current_user.role,
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="无权限执行该操作，仅限管理员",
        )
    return current_user


@router.get(
    "/users",
    response_model=list[UserInfo],
    summary="列出账号（管理员）",
)
async def list_user_accounts(
    _: CurrentUser = Depends(require_admin),
) -> list[UserInfo]:
    """返回全部账号的公开信息，管理员排在最前。"""
    records = await asyncio.to_thread(user_store.list_users)
    return [UserInfo.from_record(record) for record in records]


@router.post(
    "/users",
    response_model=UserInfo,
    status_code=status.HTTP_201_CREATED,
    summary="创建员工账号（管理员）",
)
async def create_user_account(
    payload: CreateEmployeeRequest,
    current_user: CurrentUser = Depends(require_admin),
) -> UserInfo:
    """创建一个只能访问指定部门的员工账号。

    - 用户名统一转小写；
    - 密码至少 8 位，使用 PBKDF2 哈希后保存；
    - 部门 ID 统一转小写，员工登录后无法切换到其他部门。
    """
    try:
        record = await asyncio.to_thread(
            user_store.create_employee,
            payload.username,
            payload.password.get_secret_value(),
            payload.dept_id,
        )
    except UserAlreadyExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        # InvalidAccountError 与 normalize_dept_id 的校验错误
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    logger.info(
        "管理员创建员工账号：operator=%s, username=%s, dept_id=%s",
        current_user.username,
        record.get("username"),
        record.get("dept_id"),
    )
    return UserInfo.from_record(record)


@router.delete(
    "/users/{username}",
    response_model=DeleteUserResponse,
    summary="删除员工账号（管理员）",
)
async def delete_user_account(
    username: str,
    current_user: CurrentUser = Depends(require_admin),
) -> DeleteUserResponse:
    """删除员工账号；管理员与内置账号受保护。

    删除后账号立即无法登录，已签发的 Token 也会在下次校验时失效。
    """
    try:
        record = await asyncio.to_thread(user_store.delete_employee, username)
    except UserNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ProtectedUserError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except InvalidAccountError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    logger.info(
        "管理员删除员工账号：operator=%s, username=%s, dept_id=%s",
        current_user.username,
        record.get("username"),
        record.get("dept_id"),
    )
    return DeleteUserResponse(
        username=str(record.get("username")),
        message=f"已删除员工账号 {record.get('username')}",
    )


__all__ = [
    "CreateEmployeeRequest",
    "CurrentUser",
    "DeleteUserResponse",
    "TokenResponse",
    "UserInfo",
    "authenticate_user",
    "create_access_token",
    "create_user_account",
    "delete_user_account",
    "get_current_user",
    "list_user_accounts",
    "login",
    "oauth2_scheme",
    "read_current_user",
    "require_admin",
    "router",
]
