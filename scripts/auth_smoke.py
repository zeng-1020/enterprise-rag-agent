"""登录鉴权与越权防御冒烟测试。

检查项：
1. admin_user / hr_user 能正常登录，Token 中包含 role / dept_id，有效期为 2 小时；
2. 错误密码返回 401；
3. 未携带 Token、伪造 Token、过期 Token 访问 /api/chat 均返回 401；
4. 员工访问文档管理接口返回 403，管理员访问返回 200；
5. 员工在 /api/chat 请求体中伪造 dept_id 时，服务端忽略伪造值，
   done 事件中的 dept_id 仍为 Token 内的部门；
6. 管理员可在请求体中指定 dept_id，done 事件回显该部门；
7. 管理员可列出/创建/删除员工账号；员工访问账号管理接口返回 403；
   删除后账号无法登录且旧 Token 立即失效；管理员与内置账号不可删除。

前提：服务已启动，且 .env 中的 LLM / Embedding / Qdrant 可用。
用法：
    .\\.venv\\Scripts\\python.exe scripts\\auth_smoke.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import httpx  # noqa: E402
import jwt  # noqa: E402

from app.config import settings  # noqa: E402

Check = tuple[str, bool, str]


def _is_loopback(base_url: str) -> bool:
    return httpx.URL(base_url).host in {"127.0.0.1", "localhost", "::1"}


def _configure_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:
            pass


def login(
    client: httpx.Client,
    base_url: str,
    username: str,
    password: str,
) -> httpx.Response:
    return client.post(
        f"{base_url}/api/auth/login",
        data={"username": username, "password": password},
    )


def chat_done(
    client: httpx.Client,
    base_url: str,
    token: str,
    *,
    dept_id: str | None,
    question: str,
) -> tuple[int, dict[str, Any] | None, str]:
    """调用 /api/chat 并解析 done 事件。"""
    payload: dict[str, Any] = {
        "thread_id": f"auth-smoke-{int(time.time() * 1000)}",
        "question": question,
    }
    if dept_id is not None:
        payload["dept_id"] = dept_id

    with client.stream(
        "POST",
        f"{base_url}/api/chat",
        json=payload,
        headers={"Authorization": f"Bearer {token}"},
        timeout=httpx.Timeout(180.0, connect=10.0),
    ) as response:
        if response.status_code != 200:
            return response.status_code, None, response.read().decode("utf-8", "replace")

        event_name = ""
        for line in response.iter_lines():
            if not line:
                event_name = ""
                continue
            if line.startswith("event:"):
                event_name = line[len("event:"):].strip()
                continue
            if not line.startswith("data:"):
                continue
            if event_name != "done":
                continue
            return 200, json.loads(line[len("data:"):].strip()), ""

    return 200, None, "未收到 done 事件"


def main() -> int:
    _configure_stdout()

    parser = argparse.ArgumentParser(description="JWT 鉴权与越权防御冒烟测试")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--admin-username", default="admin_user")
    parser.add_argument("--admin-password", default="admin123")
    parser.add_argument("--hr-username", default="hr_user")
    parser.add_argument("--hr-password", default="hr123456")
    parser.add_argument(
        "--admin-dept",
        default="hr_dept",
        help="管理员对话时指定的部门，默认使用已有知识库的 hr_dept",
    )
    parser.add_argument("--question", default="出差住宿标准是多少？")
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    trust_env = not _is_loopback(base)
    checks: list[Check] = []

    with httpx.Client(timeout=30.0, trust_env=trust_env) as client:
        health = client.get(f"{base}/health")
        if health.status_code != 200:
            print(f"[FAIL] 服务未就绪：{health.status_code} {health.text[:200]}")
            return 2

        # 1. 正常登录
        admin_resp = login(client, base, args.admin_username, args.admin_password)
        hr_resp = login(client, base, args.hr_username, args.hr_password)
        checks.append(("管理员登录返回 200", admin_resp.status_code == 200, admin_resp.text[:200]))
        checks.append(("员工登录返回 200", hr_resp.status_code == 200, hr_resp.text[:200]))
        if admin_resp.status_code != 200 or hr_resp.status_code != 200:
            _print_checks(checks)
            return 1

        admin_info = admin_resp.json()
        hr_info = hr_resp.json()
        admin_token = admin_info["access_token"]
        hr_token = hr_info["access_token"]

        checks.append(
            ("管理员 Token 角色为 admin", admin_info.get("role") == "admin", str(admin_info))
        )
        checks.append(
            ("员工 Token 角色为 employee", hr_info.get("role") == "employee", str(hr_info))
        )
        checks.append(
            (
                "员工 Token 携带部门",
                hr_info.get("dept_id") == settings.auth_hr_dept_id,
                str(hr_info.get("dept_id")),
            )
        )

        # 2. 解码 Token 检查声明与有效期（不校验签名，仅看内容）
        admin_claims = jwt.decode(admin_token, options={"verify_signature": False})
        hr_claims = jwt.decode(hr_token, options={"verify_signature": False})
        ttl = int(admin_claims["exp"]) - int(admin_claims["iat"])
        checks.append(
            ("Token 有效期约 2 小时（7200 秒）", ttl == settings.jwt_expire_minutes * 60, f"{ttl}s")
        )
        checks.append(
            (
                "员工 Token dept_id 声明正确",
                hr_claims.get("dept_id") == settings.auth_hr_dept_id,
                str(hr_claims.get("dept_id")),
            )
        )

        # 3. 错误密码
        bad = login(client, base, args.admin_username, "wrong-password")
        checks.append(("错误密码返回 401", bad.status_code == 401, str(bad.status_code)))

        # 4. 未携带 / 伪造 / 过期 Token
        no_token = client.post(
            f"{base}/api/chat",
            json={"thread_id": "auth-no-token", "question": "测试"},
        )
        checks.append(("无 Token 访问 /api/chat 返回 401", no_token.status_code == 401, str(no_token.status_code)))

        forged = client.post(
            f"{base}/api/chat",
            json={"thread_id": "auth-forged", "question": "测试"},
            headers={"Authorization": "Bearer not-a-real-token"},
        )
        checks.append(("伪造 Token 返回 401", forged.status_code == 401, str(forged.status_code)))

        expired = jwt.encode(
            {
                "sub": args.hr_username,
                "role": "employee",
                "dept_id": settings.auth_hr_dept_id,
                "iat": datetime.now(timezone.utc) - timedelta(hours=3),
                "exp": datetime.now(timezone.utc) - timedelta(hours=1),
            },
            settings.jwt_secret_key.get_secret_value(),
            algorithm=settings.jwt_algorithm,
        )
        expired_resp = client.post(
            f"{base}/api/chat",
            json={"thread_id": "auth-expired", "question": "测试"},
            headers={"Authorization": f"Bearer {expired}"},
        )
        checks.append(("过期 Token 返回 401", expired_resp.status_code == 401, str(expired_resp.status_code)))

        # 5. 文档管理接口仅限管理员
        hr_headers = {"Authorization": f"Bearer {hr_token}"}
        admin_headers = {"Authorization": f"Bearer {admin_token}"}

        hr_docs = client.get(f"{base}/api/docs", headers=hr_headers)
        checks.append(("员工访问文档列表返回 403", hr_docs.status_code == 403, str(hr_docs.status_code)))

        hr_delete = client.delete(
            f"{base}/api/docs/not-exists.pdf",
            params={"dept_id": settings.auth_hr_dept_id},
            headers=hr_headers,
        )
        checks.append(("员工删除文档返回 403", hr_delete.status_code == 403, str(hr_delete.status_code)))

        admin_docs = client.get(f"{base}/api/docs", headers=admin_headers)
        checks.append(("管理员访问文档列表返回 200", admin_docs.status_code == 200, str(admin_docs.status_code)))

        # 前端刷新页面时用 /api/auth/me 校验登录态并获取角色/部门
        hr_me = client.get(f"{base}/api/auth/me", headers=hr_headers)
        hr_me_data = hr_me.json() if hr_me.status_code == 200 else {}
        checks.append(
            (
                "员工 /api/auth/me 返回 200 且部门正确",
                hr_me.status_code == 200
                and hr_me_data.get("role") == "employee"
                and hr_me_data.get("dept_id") == settings.auth_hr_dept_id,
                str(hr_me_data) if hr_me.status_code == 200 else hr_me.text[:200],
            )
        )

        admin_me = client.get(f"{base}/api/auth/me", headers=admin_headers)
        admin_me_data = admin_me.json() if admin_me.status_code == 200 else {}
        checks.append(
            (
                "管理员 /api/auth/me 返回 200 且 dept_id 为空",
                admin_me.status_code == 200
                and admin_me_data.get("role") == "admin"
                and admin_me_data.get("dept_id") is None,
                str(admin_me_data) if admin_me.status_code == 200 else admin_me.text[:200],
            )
        )

        # 6. 员工伪造 dept_id：done 事件必须回显 Token 内的部门
        forged_dept = "legal_dept"
        status, done, error = chat_done(
            client,
            base,
            hr_token,
            dept_id=forged_dept,
            question=args.question,
        )
        checks.append(
            (
                "员工伪造部门时对话仍返回 200",
                status == 200 and done is not None,
                error or f"HTTP {status}",
            )
        )
        if done is not None:
            checks.append(
                (
                    "员工伪造 dept_id 被强制覆盖",
                    done.get("dept_id") == settings.auth_hr_dept_id,
                    f"请求 {forged_dept}，实际 {done.get('dept_id')}",
                )
            )

        # 7. 管理员指定部门：done 事件回显指定部门
        status, done, error = chat_done(
            client,
            base,
            admin_token,
            dept_id=args.admin_dept,
            question=args.question,
        )
        checks.append(
            (
                "管理员指定部门时对话返回 200",
                status == 200 and done is not None,
                error or f"HTTP {status}",
            )
        )
        if done is not None:
            checks.append(
                (
                    "管理员指定的 dept_id 生效",
                    done.get("dept_id") == args.admin_dept,
                    f"期望 {args.admin_dept}，实际 {done.get('dept_id')}",
                )
            )
            checks.append(
                (
                    "管理员可正常检索知识库",
                    done.get("is_relevant") == "YES",
                    f"is_relevant={done.get('is_relevant')}",
                )
            )

        # 8. 管理员增删员工账号
        admin_username = args.admin_username.strip().lower()
        hr_username = args.hr_username.strip().lower()
        created_username = f"smoke_user_{int(time.time() * 1000)}"
        created_password = "SmokePass123"

        try:
            users_resp = client.get(f"{base}/api/auth/users", headers=admin_headers)
            users_data = users_resp.json() if users_resp.status_code == 200 else []
            checks.append(
                (
                    "管理员列出账号返回 200",
                    users_resp.status_code == 200,
                    users_resp.text[:200],
                )
            )
            checks.append(
                (
                    "账号列表包含管理员且不泄露密码哈希",
                    isinstance(users_data, list)
                    and any(
                        item.get("username") == admin_username
                        and item.get("role") == "admin"
                        for item in users_data
                    )
                    and all("password_hash" not in item for item in users_data),
                    str(users_data)[:200],
                )
            )

            hr_users = client.get(f"{base}/api/auth/users", headers=hr_headers)
            checks.append(
                (
                    "员工访问账号管理返回 403",
                    hr_users.status_code == 403,
                    str(hr_users.status_code),
                )
            )

            create_resp = client.post(
                f"{base}/api/auth/users",
                json={
                    # 故意传大写与带空白的值，验证服务端统一小写/去空白
                    "username": created_username.upper(),
                    "password": created_password,
                    "dept_id": " HR_DEPT ",
                },
                headers=admin_headers,
            )
            create_data = (
                create_resp.json() if create_resp.status_code == 201 else {}
            )
            checks.append(
                (
                    "管理员创建员工账号返回 201 且字段被规范化",
                    create_resp.status_code == 201
                    and create_data.get("username") == created_username
                    and create_data.get("role") == "employee"
                    and create_data.get("dept_id") == settings.auth_hr_dept_id,
                    str(create_data)[:200] if create_resp.status_code == 201
                    else create_resp.text[:200],
                )
            )

            duplicate = client.post(
                f"{base}/api/auth/users",
                json={
                    "username": created_username,
                    "password": created_password,
                    "dept_id": "hr_dept",
                },
                headers=admin_headers,
            )
            checks.append(
                ("重复用户名返回 409", duplicate.status_code == 409, str(duplicate.status_code))
            )

            new_login = login(client, base, created_username, created_password)
            new_info = new_login.json() if new_login.status_code == 200 else {}
            new_token = new_info.get("access_token")
            checks.append(
                (
                    "新建员工可登录且部门正确",
                    new_login.status_code == 200
                    and new_info.get("dept_id") == settings.auth_hr_dept_id,
                    str(new_info)[:200] if new_login.status_code == 200
                    else new_login.text[:200],
                )
            )

            protect_admin = client.delete(
                f"{base}/api/auth/users/{admin_username}",
                headers=admin_headers,
            )
            checks.append(
                (
                    "管理员账号不可删除",
                    protect_admin.status_code == 403,
                    str(protect_admin.status_code),
                )
            )

            protect_hr = client.delete(
                f"{base}/api/auth/users/{hr_username}",
                headers=admin_headers,
            )
            checks.append(
                (
                    "内置员工账号不可删除",
                    protect_hr.status_code == 403,
                    str(protect_hr.status_code),
                )
            )

            missing = client.delete(
                f"{base}/api/auth/users/no_such_user_xyz",
                headers=admin_headers,
            )
            checks.append(
                ("删除不存在账号返回 404", missing.status_code == 404, str(missing.status_code))
            )

            delete_resp = client.delete(
                f"{base}/api/auth/users/{created_username}",
                headers=admin_headers,
            )
            checks.append(
                (
                    "管理员删除员工账号返回 200",
                    delete_resp.status_code == 200,
                    str(delete_resp.status_code),
                )
            )

            deleted_login = login(client, base, created_username, created_password)
            checks.append(
                (
                    "已删除员工无法登录",
                    deleted_login.status_code == 401,
                    str(deleted_login.status_code),
                )
            )

            if new_token:
                old_token_resp = client.get(
                    f"{base}/api/auth/me",
                    headers={"Authorization": f"Bearer {new_token}"},
                )
                checks.append(
                    (
                        "已删除员工的旧 Token 立即失效",
                        old_token_resp.status_code == 401,
                        str(old_token_resp.status_code),
                    )
                )
        finally:
            # 中途失败时也清理测试账号，避免污染用户库
            client.delete(
                f"{base}/api/auth/users/{created_username}",
                headers=admin_headers,
            )

    _print_checks(checks)
    return 0 if all(ok for _, ok, _ in checks) else 1


def _print_checks(checks: list[Check]) -> None:
    print("-" * 72)
    for name, ok, detail in checks:
        suffix = f"  ({detail})" if detail and not ok else ""
        print(f"[{'PASS' if ok else 'FAIL'}] {name}{suffix}")
    print("-" * 72)
    failed = sum(1 for _, ok, _ in checks if not ok)
    if failed:
        print(f"[FAIL] {failed} 项未通过")
    else:
        print(f"[PASS] 鉴权冒烟检查全部通过（{len(checks)} 项）")


if __name__ == "__main__":
    raise SystemExit(main())
