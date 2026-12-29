"""LangGraph 状态定义。

状态在节点之间流转，每个节点只需返回自己更新的字段，
LangGraph 会自动合并到全局状态中。

字段说明：
- ``messages``: 对话消息列表，使用 ``add_messages`` reducer 实现追加合并；
- ``turn_id``: 每轮独立标识，用于拒绝超时后读到的其他轮次检查点；
- ``retrieval_runs`` 与 ``attempted_queries``: 每次检索的统计和去重用查询；
- ``repeated_query``: 检索重写未提供新查询，此时提前结束；
- ``citation_report``: 正文引用编号、来源与原文匹配情况；
- ``question``: 用户当前问题；
- ``standalone_question``: 补全追问指代后的问题，供评估和生成理解原意；
- ``retrieval_query``: 当前检索使用的查询；首轮为补全/原始问题，重写后更新；
- ``query_condensed``: 本轮检索查询是否经过历史上下文补全；
- ``dept_id``: 部门 ID，贯穿检索链路，用于强制多租户过滤；
- ``role``: 当前用户角色（admin / employee），由鉴权层写入，供 Prompt 与策略使用；
- ``sub_chunks``: 混合检索命中的父块代表子块（含 payload）；
- ``parent_contexts``: 去重后的父块文本，作为生成阶段的上下文；
- ``context_usage``: 本轮上下文用量统计（保留块数、Token 用量等，仅观测）；
- ``history_summary``: 超出最近若干轮之外的早期对话滚动摘要；
- ``history_summarized_turns``: 已压缩进 ``history_summary`` 的轮数；
- ``is_relevant``: 相关性判定结果，只允许 YES / NO；
- ``retry_count``: 检索/评估的重试次数，初始为 0，供后续条件边控制循环。
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, NotRequired, TypedDict
from uuid import uuid4

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages

from app.core.tenant import normalize_dept_id


class AgentState(TypedDict):
    """RAG Agent 的全局状态。"""

    messages: Annotated[list[BaseMessage], add_messages]
    turn_id: str
    question: str
    standalone_question: str
    retrieval_query: str
    query_condensed: bool
    dept_id: str
    role: Literal["admin", "employee"]
    sub_chunks: list[dict[str, Any]]
    parent_contexts: list[str]
    context_usage: dict[str, Any]
    citation_report: dict[str, Any]
    retrieval_runs: list[dict[str, Any]]
    attempted_queries: list[str]
    repeated_query: bool
    # 以下字段由 summarize 节点写入并随 Checkpointer 跨轮保留，
    # 因此不放进 create_initial_state，避免每轮输入把它们覆盖成空值。
    history_summary: NotRequired[str]
    history_summarized_turns: NotRequired[int]
    is_relevant: Literal["YES", "NO"]
    retry_count: int


def create_initial_state(
    question: str,
    dept_id: str,
    role: Literal["admin", "employee"] = "employee",
) -> AgentState:
    """构造图执行所需的初始状态。

    TypedDict 本身不支持字段默认值，因此通过工厂函数统一初始化各字段：
    ``retry_count=0``、``is_relevant="NO"``、``query_condensed=False``、
    ``context_usage={}``，检索结果为空。

    Args:
        question: 用户问题。
        dept_id: 部门 ID，检索时用于强制过滤。
        role: 当前用户角色，由鉴权层传入，写入 State 供后续节点使用。

    Returns:
        初始化完成的 AgentState。

    Raises:
        ValueError: question / dept_id 为空，或 role 不合法。
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question 不能为空")
    if role not in ("admin", "employee"):
        raise ValueError("role 必须是 admin 或 employee")

    normalized_question = question.strip()
    # 部门 ID 统一小写：Qdrant 的 keyword 过滤区分大小写，
    # 大小写混用会让同一部门被拆成多个租户。
    normalized_dept_id = normalize_dept_id(dept_id)

    state: AgentState = {
        # 初始消息包含本轮用户问题，generate_node 会把模型回答追加进来
        "messages": [HumanMessage(content=normalized_question)],
        "turn_id": uuid4().hex,
        "question": normalized_question,
        "standalone_question": normalized_question,
        # 首轮检索直接使用原始问题；condense_node / rewrite_node 会在此基础上更新
        "retrieval_query": normalized_question,
        "query_condensed": False,
        "dept_id": normalized_dept_id,
        "role": role,
        "sub_chunks": [],
        "parent_contexts": [],
        "context_usage": {},
        "citation_report": {},
        "retrieval_runs": [],
        "attempted_queries": [],
        "repeated_query": False,
        # 初始视为不相关，只有评估节点输出 YES 后才进入生成阶段
        "is_relevant": "NO",
        "retry_count": 0,
    }
    return state
