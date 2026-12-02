"""部门 ID（``dept_id``）标准化。

多租户隔离依赖 Qdrant 的 keyword 精确匹配，而 keyword 匹配区分大小写：
``HR_dept`` 与 ``hr_dept`` 会被当成两个租户，导致同一部门查不到数据。

因此所有数据入口（上传、迁移、删除、鉴权、Agent 初始状态）和检索入口
（向量检索、BM25、Dify）都必须经过 :func:`normalize_dept_id`，统一为
“去掉首尾空白 + 转小写”的形式。历史大写数据可用
``scripts/normalize_dept_ids.py`` 一次性迁移。
"""

from __future__ import annotations

MAX_DEPT_ID_LENGTH = 128


def normalize_dept_id(value: object, *, field: str = "dept_id") -> str:
    """校验并标准化部门 ID。

    Args:
        value: 待标准化的部门 ID，必须是字符串。
        field: 出错信息中使用的字段名，便于定位是哪个入参不合法。

    Returns:
        去掉首尾空白并转为小写的部门 ID。

    Raises:
        ValueError: 不是字符串、为空（含纯空白）或超过 128 个字符。
    """
    if not isinstance(value, str):
        raise ValueError(
            f"{field} 必须是字符串，实际类型：{type(value).__name__}"
        )

    normalized = value.strip().lower()
    if not normalized:
        raise ValueError(f"{field} 不能为空")
    if len(normalized) > MAX_DEPT_ID_LENGTH:
        raise ValueError(
            f"{field} 长度不能超过 {MAX_DEPT_ID_LENGTH} 个字符"
        )
    return normalized


__all__ = ["MAX_DEPT_ID_LENGTH", "normalize_dept_id"]
