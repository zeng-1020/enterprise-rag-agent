"""上传接口冒烟测试。

用法（服务需已启动）：
    .venv\\Scripts\\python.exe scripts\\upload_smoke.py
    .venv\\Scripts\\python.exe scripts\\upload_smoke.py --base-url http://127.0.0.1:8000

覆盖场景：
1. 首次上传 -> ``created``；
2. 内容相同重复上传 -> ``unchanged``，不重复写向量；
3. 内容变化后上传 -> ``updated``，旧版本分块被停用；
4. 损坏 PDF / 空文件 / 非 PDF 后缀 -> 400；
5. ``GET /api/docs`` 能按部门列出刚上传的文档；
6. ``PATCH /api/docs/{doc_id}/department`` 能把文档迁移到目标部门；
7. 迁移后源部门列表为空、目标部门可见；
8. 同部门迁移 400、不存在文档 404；
9. 迁回原部门后，上传结束后 ``tmp/`` 不残留 UUID 命名的临时文件；
10. ``DELETE /api/docs/{doc_id}`` 能删除文档并返回删除分块数；
11. 重复删除同一文档 -> 404。

脚本使用随机 ``dept_id``，不会读写其他租户的数据；每次运行都会向
Qdrant 写入少量测试向量，建议只在开发/冒烟集合上执行。

文档管理接口仅限管理员，脚本默认使用内置管理员账号登录获取 JWT：
    admin_user / admin123
"""

from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

import httpx
import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TMP_DIR = PROJECT_ROOT / "tmp"

# 两个版本的正文：只有年假天数不同，用于验证版本更新
DOC_V1 = (
    "Employee Handbook\n"
    "Annual leave policy: employees receive 10 days of paid leave per year.\n"
    "Expense policy: submit receipts within 10 working days."
)
DOC_V2 = DOC_V1.replace("10 days of paid leave", "15 days of paid leave")

EXPECTED_ERRORS = [
    ("broken.pdf", b"%PDF-1.4 broken", "PDF 解析失败"),
    ("empty.pdf", b"", "上传文件为空"),
    ("not_pdf.txt", b"hello", "仅支持 PDF"),
]


def build_pdf(text: str) -> bytes:
    """用 PyMuPDF 生成一份最小 PDF，返回字节内容。"""
    document = pymupdf.open()
    try:
        page = document.new_page()
        y = 72.0
        for line in text.splitlines():
            page.insert_text((72, y), line, fontsize=12)
            y += 20
        return document.tobytes()
    finally:
        document.close()


def upload(
    client: httpx.Client,
    base_url: str,
    filename: str,
    content: bytes,
    dept_id: str,
    doc_id: str,
    content_type: str = "application/pdf",
) -> httpx.Response:
    return client.post(
        f"{base_url}/api/docs/upload",
        files={"file": (filename, content, content_type)},
        data={"dept_id": dept_id, "doc_id": doc_id},
        timeout=120.0,
    )


def list_documents(
    client: httpx.Client,
    base_url: str,
    dept_id: str,
) -> list[dict]:
    response = client.get(
        f"{base_url}/api/docs",
        params={"dept_id": dept_id},
        timeout=30.0,
    )
    check(
        response.status_code == 200,
        f"查询文档列表失败：{response.status_code} {response.text}",
    )
    return response.json()


def move_department(
    client: httpx.Client,
    base_url: str,
    doc_id: str,
    dept_id: str,
    new_dept_id: str,
) -> httpx.Response:
    return client.patch(
        f"{base_url}/api/docs/{doc_id}/department",
        json={"dept_id": dept_id, "new_dept_id": new_dept_id},
        timeout=30.0,
    )


def delete_document(
    client: httpx.Client,
    base_url: str,
    doc_id: str,
    dept_id: str,
) -> httpx.Response:
    return client.delete(
        f"{base_url}/api/docs/{doc_id}",
        params={"dept_id": dept_id},
        timeout=30.0,
    )


def uuid_temp_files() -> set[str]:
    """列出 tmp/ 下 UUID 命名的临时 PDF（接口只使用这种命名）。"""
    if not TMP_DIR.is_dir():
        return set()
    result = set()
    for path in TMP_DIR.glob("*.pdf"):
        stem = path.stem
        if len(stem) == 32:
            try:
                uuid.UUID(stem)
            except ValueError:
                continue
            result.add(path.name)
    return result


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> int:
    parser = argparse.ArgumentParser(description="POST /api/docs/upload 冒烟测试")
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="服务地址，默认 http://127.0.0.1:8000",
    )
    parser.add_argument("--username", default="admin_user")
    parser.add_argument("--password", default="admin123")
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")

    dept_id = f"upload_smoke_{uuid.uuid4().hex[:8]}"
    target_dept = f"{dept_id}_target"
    doc_id = "upload_smoke.pdf"
    v1 = build_pdf(DOC_V1)
    v2 = build_pdf(DOC_V2)
    before = uuid_temp_files()

    with httpx.Client(timeout=10.0) as anon:
        login = anon.post(
            f"{base_url}/api/auth/login",
            data={"username": args.username, "password": args.password},
        )
    check(
        login.status_code == 200,
        f"登录失败：{login.status_code} {login.text}",
    )
    token_info = login.json()
    print(
        f"[0/11] login        user={token_info['username']} "
        f"role={token_info['role']} dept={token_info['dept_id']}"
    )
    headers = {"Authorization": f"Bearer {token_info['access_token']}"}

    with httpx.Client(headers=headers) as client:
        # 1. 首次上传
        resp = upload(client, base_url, "upload_smoke.pdf", v1, dept_id, doc_id)
        check(resp.status_code == 200, f"首次上传失败：{resp.status_code} {resp.text}")
        body = resp.json()
        check(body["status"] == "created", f"首次上传状态应为 created：{body}")
        check(body["chunk_count"] >= 1, f"切块数量异常：{body}")
        check(body["written_points"] == body["chunk_count"], f"写入点数异常：{body}")
        check(body["deactivated_points"] == 0, f"首次上传不应停用分块：{body}")
        ocr = body.get("ocr")
        check(
            isinstance(ocr, dict) and isinstance(ocr.get("pages_total"), int),
            f"缺少 OCR 页级诊断：{body}",
        )
        check(bool(ocr.get("pages_text")), f"文字版 PDF 应识别出文本页：{ocr}")
        check(isinstance(body.get("warnings"), list), f"warnings 应为列表：{body}")
        check(
            len(body.get("ingest_hash", "")) == 64 and body["ingest_hash"] != body["doc_hash"],
            f"应区分原文件哈希和入库版本哈希：{body}",
        )
        print(f"[1/11] created     切块={body['chunk_count']} 耗时={body['elapsed_seconds']}s")

        # 2. 相同内容重复上传
        resp = upload(client, base_url, "upload_smoke.pdf", v1, dept_id, doc_id)
        check(resp.status_code == 200, f"重复上传失败：{resp.status_code} {resp.text}")
        body = resp.json()
        check(body["status"] == "unchanged", f"重复上传状态应为 unchanged：{body}")
        check(body["written_points"] == 0, f"unchanged 不应写入向量：{body}")
        print("[2/11] unchanged   未重复写入")

        # 3. 内容变化
        resp = upload(client, base_url, "upload_smoke.pdf", v2, dept_id, doc_id)
        check(resp.status_code == 200, f"更新上传失败：{resp.status_code} {resp.text}")
        body = resp.json()
        check(body["status"] == "updated", f"更新上传状态应为 updated：{body}")
        check(body["written_points"] >= 1, f"更新后应写入新向量：{body}")
        check(body["deactivated_points"] >= 1, f"更新后应停用旧向量：{body}")
        print(
            f"[3/11] updated     写入={body['written_points']} "
            f"停用={body['deactivated_points']}"
        )

        # 4. 异常输入
        for filename, content, expected in EXPECTED_ERRORS:
            resp = upload(client, base_url, filename, content, dept_id, f"{dept_id}_{filename}")
            check(
                resp.status_code == 400,
                f"{filename} 应返回 400，实际 {resp.status_code}：{resp.text}",
            )
            check(
                expected in resp.text,
                f"{filename} 错误信息应包含“{expected}”：{resp.text}",
            )
        print("[4/11] errors      损坏 PDF / 空文件 / 非 PDF 均返回 400")

        # 5. 文档列表：刚上传的文档应出现在当前部门
        active_chunks = body["chunk_count"]
        documents = list_documents(client, base_url, dept_id)
        matched = [item for item in documents if item["doc_id"] == doc_id]
        check(len(matched) == 1, f"文档列表应恰好包含 1 条 {doc_id}：{documents}")
        check(matched[0]["dept_id"] == dept_id, f"文档部门不符：{matched[0]}")
        check(matched[0]["filename"] == "upload_smoke.pdf", f"文件名不符：{matched[0]}")
        check(
            matched[0]["chunk_count"] == active_chunks,
            f"列表分块数应为 {active_chunks}：{matched[0]}",
        )
        print(f"[5/11] list         {matched[0]['dept_id']} / {active_chunks} chunks")

        # 6. 迁移到目标部门
        resp = move_department(client, base_url, doc_id, dept_id, target_dept)
        check(
            resp.status_code == 200,
            f"迁移部门失败：{resp.status_code} {resp.text}",
        )
        moved = resp.json()
        check(
            moved["updated_points"] == active_chunks,
            f"迁移点数应为 {active_chunks}：{moved}",
        )
        print(f"[6/11] move         {dept_id} -> {target_dept}，{active_chunks} points")

        # 7. 迁移后源部门不可见，目标部门可见
        check(
            not list_documents(client, base_url, dept_id),
            "迁移后源部门仍能查到有效文档",
        )
        target_documents = list_documents(client, base_url, target_dept)
        check(
            any(item["doc_id"] == doc_id for item in target_documents),
            f"目标部门未查到文档：{target_documents}",
        )
        print("[7/11] isolated     源部门为空，目标部门可见")

        # 8. 迁移参数错误
        resp = move_department(client, base_url, doc_id, target_dept, target_dept)
        check(resp.status_code == 400, f"同部门迁移应返回 400：{resp.status_code} {resp.text}")
        resp = move_department(client, base_url, "missing.pdf", dept_id, target_dept)
        check(resp.status_code == 404, f"不存在文档应返回 404：{resp.status_code} {resp.text}")
        print("[8/11] errors      同部门 400 / 不存在 404")

        # 9. 迁回原部门并检查临时文件
        resp = move_department(client, base_url, doc_id, target_dept, dept_id)
        check(
            resp.status_code == 200,
            f"迁回原部门失败：{resp.status_code} {resp.text}",
        )
        check(
            any(item["doc_id"] == doc_id for item in list_documents(client, base_url, dept_id)),
            "迁回后原部门未查到文档",
        )
        leaked = uuid_temp_files() - before
        check(not leaked, f"tmp/ 残留临时文件：{sorted(leaked)}")
        print("[9/11] cleanup     已迁回原部门，无临时文件残留")

        # 10. 删除文档：返回删除分块数，列表不再可见
        resp = delete_document(client, base_url, doc_id, dept_id)
        check(resp.status_code == 200, f"删除失败：{resp.status_code} {resp.text}")
        deleted = resp.json()
        # 硬删除会连同历史版本一起移除，因此删除点数不少于当前有效分块数
        check(
            deleted["deleted_points"] >= active_chunks,
            f"删除分块数应不少于 {active_chunks}：{deleted}",
        )
        check(
            not list_documents(client, base_url, dept_id),
            "删除后仍能查到文档",
        )
        print(f"[10/11] delete     删除 {deleted['deleted_points']} 个分块（含历史），列表已清空")

        # 11. 重复删除 -> 404
        resp = delete_document(client, base_url, doc_id, dept_id)
        check(resp.status_code == 404, f"重复删除应返回 404：{resp.status_code} {resp.text}")
        print("[11/11] errors     重复删除 404")

    print(f"\n全部通过（dept_id={dept_id}, doc_id={doc_id}）")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AssertionError as exc:
        print(f"\n冒烟测试失败：{exc}", file=sys.stderr)
        sys.exit(1)
    except httpx.HTTPError as exc:
        print(f"\n无法连接服务：{exc}", file=sys.stderr)
        print("请先启动服务：.venv\\Scripts\\python.exe -m uvicorn app.main:app --port 8000")
        sys.exit(2)

