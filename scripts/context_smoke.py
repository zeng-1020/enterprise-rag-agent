"""上下文治理自检：无 Token 裁剪、6 轮原文 + 滚动摘要、会话字符上限、60s 超时降级。

不依赖云端模型与 Qdrant，可在任意环境执行：
    .venv\\Scripts\\python.exe scripts\\context_smoke.py

覆盖场景：
1. 默认配置：单轮超时 60s、保留最近 6 轮、会话累计上限 6000 字符；
2. 上下文整理：父块去重后全部保留，不再按 Token 预算裁剪；
3. 历史拆分：一轮 = 用户提问 + 助手回答，当前问题不计入历史；
4. 滚动摘要：超过 6 轮的早期轮次增量压缩，摘要失败不阻断；
5. 补全与生成 Prompt 同时包含摘要与最近 6 轮原文；
6. 会话字符统计：只统计用户与助手消息，超过 6000 返回新开会话提醒；
7. 单轮超时：已输出部分答案 / 已检索到父块 / 尚未检索 三种分层降级。
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from langchain_core.messages import (  # noqa: E402
    AIMessage,
    HumanMessage,
    SystemMessage,
)

from app.agent import nodes  # noqa: E402
from app.agent.context import (  # noqa: E402
    count_tokens,
    select_parent_contexts,
    warm_up_tokenizer,
)
from app.agent.history import (  # noqa: E402
    clean_summary,
    collect_recent_history,
    split_completed_turns,
)
from app.agent.state import create_initial_state  # noqa: E402
from app.agent.stream import (  # noqa: E402
    TIMEOUT_DEGRADED_PREFIX,
    TIMEOUT_FALLBACK_MESSAGE,
    TIMEOUT_PARTIAL_NOTICE,
    build_timeout_degraded_answer,
    count_conversation_chars,
    stream_agent_events,
)
from app.api import chat as chat_api  # noqa: E402
from app.config import settings  # noqa: E402

checks = 0


def _configure_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:
            pass


def check(condition: bool, message: str) -> None:
    global checks
    checks += 1
    if not condition:
        raise AssertionError(message)


def run(coro):
    return asyncio.run(coro)


def make_turns(count: int) -> list:
    """构造 count 轮已完成的对话消息。"""
    messages = []
    for index in range(1, count + 1):
        messages.append(HumanMessage(content=f"历史问题{index}"))
        messages.append(AIMessage(content=f"历史回答{index}"))
    return messages


class FakeModel:
    """记录 Prompt 并返回固定文本的假模型。"""

    def __init__(self, response: str) -> None:
        self.response = response
        self.prompts: list[str] = []

    async def ainvoke(self, messages):
        self.prompts.append("\n".join(str(m.content) for m in messages))
        return AIMessage(content=self.response)

    async def astream(self, messages):
        self.prompts.append("\n".join(str(m.content) for m in messages))
        yield AIMessage(content=self.response)


class FakeSnapshot:
    def __init__(self, values):
        self.values = values


class StateGraphStub:
    def __init__(self, values=None):
        self.values = values or {}

    async def aget_state(self, config):
        return FakeSnapshot(self.values)


class HangingGraph(StateGraphStub):
    """模拟卡住的图：可选先输出一个 token 再挂起。"""

    def __init__(self, *, emit_chunk: bool = False, values=None):
        super().__init__(values)
        self.emit_chunk = emit_chunk

    async def astream_events(self, initial_state, config=None, version="v2"):
        if self.emit_chunk:
            yield {
                "event": "on_chat_model_stream",
                "metadata": {"langgraph_node": "generate"},
                "name": "FakeChatModel",
                "data": {"chunk": AIMessage(content="部分回答")},
            }
        await asyncio.sleep(5)


async def collect_events(gen):
    return [item async for item in gen]


# ---------------------------------------------------------------------
# 1. 默认配置
# ---------------------------------------------------------------------
def test_default_settings() -> None:
    check(settings.chat_turn_timeout_seconds == 60.0, "单轮超时应为 60s")
    check(settings.context_history_max_turns == 6, "最近原文轮数应为 6")
    check(settings.conversation_max_chars == 6000, "会话字符上限应为 6000")
    check(settings.context_history_summary_max_chars > 0, "摘要字符上限应大于 0")


# ---------------------------------------------------------------------
# 2. 上下文不再按 Token 裁剪
# ---------------------------------------------------------------------
def test_context_keeps_all_parents() -> None:
    huge_a = "甲" * 5000
    huge_b = "乙" * 5000
    selection = select_parent_contexts(
        [huge_a, huge_b, huge_a, "   "],
        system_prompt="系统提示",
        question="问题",
    )
    check(selection.contexts == (huge_a, huge_b), "应去重并保留全部父块")
    check(selection.kept_blocks == 2, "应保留 2 个不同父块")
    check(selection.context_tokens >= count_tokens(huge_a), "应统计资料 Token")
    check(selection.char_count >= len(huge_a) + len(huge_b), "应统计资料字符数")
    usage = selection.as_dict()
    check(
        "budget_tokens" not in usage and "truncated" not in usage,
        "context_usage 不应再暴露预算裁剪字段",
    )


def test_generate_uses_all_contexts() -> None:
    model = FakeModel("依据 [1] 回答。")
    long_context = "很长的资料" * 2000
    state = {
        "question": "问题",
        "dept_id": "context_smoke",
        "parent_contexts": [long_context],
    }
    with patch.object(nodes, "get_llm", return_value=model):
        result = run(nodes.generate_node(state))
    check(result["messages"][0].content == "依据 [1] 回答。", "应正常生成答案")
    check(long_context in model.prompts[0], "超长父块不应被裁剪")
    check(result["context_usage"]["kept_blocks"] == 1, "应记录保留块数")
    check(result["context_usage"]["refused"] is False, "应标记未拒答")


# ---------------------------------------------------------------------
# 3. 历史拆分与最近轮次
# ---------------------------------------------------------------------
def test_history_split() -> None:
    messages = make_turns(8) + [HumanMessage(content="当前问题")]
    turns = split_completed_turns(messages, question="当前问题")
    check(len(turns) == 8, f"应拆分出 8 轮，实际 {len(turns)}")
    check(turns[0].user == "历史问题1", "第一轮用户文本错误")
    check(turns[0].assistant == "历史回答1", "第一轮助手文本错误")
    check(turns[-1].user == "历史问题8", "最后一轮用户文本错误")

    recent = collect_recent_history(
        messages, question="当前问题", max_turns=6
    )
    check("历史问题3" in recent and "历史问题8" in recent, "应保留最近 6 轮")
    check(
        "历史问题1" not in recent and "历史问题2" not in recent,
        "更早轮次不应出现在最近对话",
    )
    check("当前问题" not in recent, "不应包含当前问题")

    # 无助手回答的旧问题仍可作为一轮保留
    incomplete = [
        HumanMessage(content="未回答的问题"),
        HumanMessage(content="当前问题"),
    ]
    turns_incomplete = split_completed_turns(incomplete, question="当前问题")
    check(len(turns_incomplete) == 1, "缺助手回答的旧问题应保留为 1 轮")
    check(turns_incomplete[0].assistant == "", "缺失的助手回答应为空")


def test_clean_summary() -> None:
    cleaned = clean_summary("摘要：用户询问年假天数。", max_chars=100)
    check(cleaned == "用户询问年假天数。", f"摘要前缀未清理：{cleaned}")
    truncated = clean_summary("甲" * 50, max_chars=10)
    check(
        len(truncated) == 11 and truncated.endswith("…"),
        "摘要超长应截断并加省略号",
    )


# ---------------------------------------------------------------------
# 4. 滚动摘要
# ---------------------------------------------------------------------
def test_summarize_rolling() -> None:
    messages = make_turns(8) + [HumanMessage(content="当前问题")]
    state = {
        "question": "当前问题",
        "dept_id": "context_smoke",
        "messages": messages,
    }
    model = FakeModel("摘要：历史问题1与历史问题2")
    with patch.object(nodes, "get_llm", return_value=model):
        update = run(nodes.summarize_node(state))
    check(update.get("history_summarized_turns") == 2, "8 轮应把前 2 轮压缩进摘要")
    check(
        "历史问题1与历史问题2" in update.get("history_summary", ""),
        "摘要内容错误",
    )
    prompt = model.prompts[0]
    check(
        "历史问题1" in prompt and "历史问题2" in prompt,
        "摘要应包含最早的 2 轮",
    )
    check("历史问题3" not in prompt, "最近 6 轮不应进入摘要")
    check("当前问题" not in prompt, "当前问题不应进入摘要")

    # 增量摘要：下一轮只新增第 3 轮，并带上旧摘要
    messages_next = make_turns(9) + [HumanMessage(content="当前问题")]
    state_next = {
        "question": "当前问题",
        "dept_id": "context_smoke",
        "messages": messages_next,
        "history_summary": "旧摘要：历史问题1与历史问题2",
        "history_summarized_turns": 2,
    }
    model_next = FakeModel("新摘要：历史问题1、2、3")
    with patch.object(nodes, "get_llm", return_value=model_next):
        update_next = run(nodes.summarize_node(state_next))
    check(update_next.get("history_summarized_turns") == 3, "应累计已摘要 3 轮")
    prompt_next = model_next.prompts[0]
    check(
        "旧摘要：历史问题1与历史问题2" in prompt_next,
        "应把旧摘要交给模型合并",
    )
    check("历史问题3" in prompt_next, "应包含新增的第 3 轮")
    check(
        prompt_next.count("历史问题1") == 1 and prompt_next.count("历史问题2") == 1,
        "已摘要的旧轮次不应作为新增对话重复送入",
    )
    check("历史问题4" not in prompt_next, "最近 6 轮不应进入摘要")

    # 不超过 6 轮不调用模型
    state_small = {
        "question": "当前问题",
        "dept_id": "context_smoke",
        "messages": make_turns(6) + [HumanMessage(content="当前问题")],
    }
    with patch.object(
        nodes, "get_llm", side_effect=AssertionError("不应调用模型")
    ):
        small_update = run(nodes.summarize_node(state_small))
    check(small_update == {}, "不超过 6 轮时不应生成摘要")

    # 摘要失败不阻断
    state_fail = {
        "question": "当前问题",
        "dept_id": "context_smoke",
        "messages": messages,
        "history_summary": "旧摘要",
        "history_summarized_turns": 0,
    }
    with patch.object(nodes, "get_llm", side_effect=RuntimeError("模型不可用")):
        fail_update = run(nodes.summarize_node(state_fail))
    check(fail_update == {}, "摘要失败应保留原状态继续问答")


# ---------------------------------------------------------------------
# 5. 补全与生成同时使用摘要 + 最近 6 轮
# ---------------------------------------------------------------------
def test_condense_uses_summary_and_recent() -> None:
    model = FakeModel("病假有多少天？")
    state = {
        "question": "那病假呢？",
        "dept_id": "context_smoke",
        "history_summary": "更早的摘要：用户问过年假。",
        "messages": [
            HumanMessage(content="年假有几天？"),
            AIMessage(content="入职满一年有 10 天。"),
            HumanMessage(content="那病假呢？"),
        ],
    }
    with patch.object(nodes, "get_llm", return_value=model):
        update = run(nodes.condense_node(state))
    check(update["retrieval_query"] == "病假有多少天？", "补全查询错误")
    check(update["query_condensed"] is True, "应标记已补全")
    prompt = model.prompts[0]
    check("更早的摘要：用户问过年假。" in prompt, "补全 Prompt 缺少历史摘要")
    check(
        "年假有几天" in prompt and "入职满一年有 10 天" in prompt,
        "补全 Prompt 缺少最近对话",
    )
    check(prompt.count("那病假呢？") == 1, "当前问题不应重复出现在最近对话中")

    with patch.object(nodes, "get_llm", side_effect=RuntimeError("模型不可用")):
        fallback = run(nodes.condense_node(state))
    check(fallback["retrieval_query"] == "那病假呢？", "补全失败应回退原问题")
    check(fallback["query_condensed"] is False, "补全失败不应标记已改写")


def test_generate_prompt_contains_history() -> None:
    summary = "早期摘要：用户问过年假。"
    recent = "用户：年假有几天？\n助手：入职满一年有 10 天。"
    messages = nodes.build_generate_messages(
        "那病假呢？",
        ["病假资料"],
        history_summary=summary,
        recent_history=recent,
    )
    human_text = messages[-1].content
    check(summary in human_text, "生成 Prompt 缺少历史摘要")
    check("年假有几天" in human_text, "生成 Prompt 缺少最近对话")
    check("病假资料" in human_text, "生成 Prompt 缺少参考资料")
    check("不作为事实依据" in human_text, "生成 Prompt 应声明历史不作为事实依据")
    check("对话历史" in messages[0].content, "系统提示应包含历史使用约束")


def test_generate_node_injects_history() -> None:
    model = FakeModel("病假资料显示…… [1]")
    state = {
        "question": "那病假呢？",
        "dept_id": "context_smoke",
        "history_summary": "早期摘要：用户问过年假。",
        "parent_contexts": ["病假资料"],
        "messages": [
            HumanMessage(content="年假有几天？"),
            AIMessage(content="入职满一年有 10 天。"),
            HumanMessage(content="那病假呢？"),
        ],
    }
    with patch.object(nodes, "get_llm", return_value=model):
        result = run(nodes.generate_node(state))
    prompt = model.prompts[0]
    check("早期摘要：用户问过年假。" in prompt, "生成节点未注入摘要")
    check("年假有几天" in prompt, "生成节点未注入最近对话")
    check(result["messages"][0].content.startswith("病假资料"), "生成结果异常")


# ---------------------------------------------------------------------
# 6. 会话累计字符上限 6000
# ---------------------------------------------------------------------
def test_conversation_char_count() -> None:
    messages = [
        HumanMessage(content="甲" * 10),
        AIMessage(content="乙" * 20),
        SystemMessage(content="系统消息不计入"),
    ]
    check(count_conversation_chars(messages) == 30, "只应统计用户与助手消息字符")
    check(count_conversation_chars(None) == 0, "空消息应为 0")


def test_window_limit_check_and_stream() -> None:
    existing = [
        HumanMessage(content="甲" * 3000),
        AIMessage(content="乙" * 2990),
    ]
    graph = StateGraphStub({"messages": existing})
    config = {"configurable": {"thread_id": "window-thread"}}
    window_chars = run(chat_api._count_window_chars(graph, config, "丙" * 11))
    check(window_chars == 6001, f"累计字符计算错误：{window_chars}")

    events = run(
        collect_events(
            chat_api._stream_window_limit("window-thread", "hr_dept", 6001)
        )
    )
    answer = "".join(
        json.loads(event["data"])["delta"]
        for event in events
        if event.get("event") == "answer"
    )
    done = json.loads([e for e in events if e.get("event") == "done"][-1]["data"])
    check("6000" in answer and "新对话" in answer, f"提醒文案不完整：{answer}")
    check(done.get("window_limit_exceeded") is True, "done 应标记超限")
    check(done.get("window_chars") == 6001, "done 应返回累计字符数")
    check(done.get("window_limit") == 6000, "done 应返回上限")


# ---------------------------------------------------------------------
# 7. 单轮超时分层降级
# ---------------------------------------------------------------------
def test_timeout_partial_answer() -> None:
    graph = HangingGraph(emit_chunk=True, values={})
    state = create_initial_state("问题", "context_smoke")
    config = {"configurable": {"thread_id": "timeout-partial"}}
    events = run(
        collect_events(
            stream_agent_events(graph, state, config, timeout_seconds=0.05)
        )
    )
    answer = "".join(data["delta"] for name, data in events if name == "answer")
    done = [data for name, data in events if name == "done"][-1]
    check("部分回答" in answer, "应保留已输出的部分答案")
    check(TIMEOUT_PARTIAL_NOTICE.strip() in answer, "应追加超时部分内容提示")
    check(done.get("timed_out") is True, "done 应标记 timed_out")


def test_timeout_degraded_excerpts() -> None:
    long_text = "资料甲" * 200
    state = create_initial_state("问题", "context_smoke")
    graph = HangingGraph(
        values={
            "turn_id": state["turn_id"],
            "dept_id": "context_smoke",
            "parent_contexts": [long_text, "资料乙"],
        }
    )
    config = {"configurable": {"thread_id": "timeout-excerpt"}}
    events = run(
        collect_events(
            stream_agent_events(graph, state, config, timeout_seconds=0.05)
        )
    )
    answer = "".join(data["delta"] for name, data in events if name == "answer")
    done = [data for name, data in events if name == "done"][-1]
    check(answer.startswith(TIMEOUT_DEGRADED_PREFIX), "应返回超时说明 + 资料节选")
    check("[1]" in answer and "[2] 资料乙" in answer, "应返回已检索到的父块节选")
    check("…" in answer, "过长父块应截断为节选")
    check(done.get("timed_out") is True, "done 应标记 timed_out")

    degraded = build_timeout_degraded_answer(["一", "二", "三", "四"])
    check("[4]" not in degraded and "[3]" in degraded, "最多返回前 3 个父块")


def test_timeout_without_retrieval() -> None:
    graph = HangingGraph(values={})
    state = create_initial_state("问题", "context_smoke")
    config = {"configurable": {"thread_id": "timeout-empty"}}
    events = run(
        collect_events(
            stream_agent_events(graph, state, config, timeout_seconds=0.05)
        )
    )
    answer = "".join(data["delta"] for name, data in events if name == "answer")
    done = [data for name, data in events if name == "done"][-1]
    check(answer == TIMEOUT_FALLBACK_MESSAGE, "未检索到资料时应返回固定超时文案")
    check(done.get("timed_out") is True, "done 应标记 timed_out")


def test_assessment_skips_absent_evidence() -> None:
    state = {"question": "问题", "dept_id": "context_smoke", "parent_contexts": []}
    with patch.object(
        nodes, "get_llm", side_effect=AssertionError("不应调用模型")
    ):
        decision = run(nodes.evaluate_node(state))
    check(decision["is_relevant"] == "NO", "无资料应判为 NO")


def test_abstain_returns_no_evidence() -> None:
    result = run(
        nodes.abstain_node(
            {"question": "问题", "dept_id": "context_smoke", "retry_count": 2}
        )
    )
    check(
        result["messages"][0].content == nodes.NO_EVIDENCE_REFUSAL,
        "重试耗尽应返回固定无资料拒答",
    )


def test_graph_multi_turn_summary_persistence() -> None:
    """真实 LangGraph + Checkpointer：第 8 轮起生成摘要并跨轮保留。"""
    from app.agent.graph import build_agent_graph

    try:
        from langgraph.checkpoint.memory import InMemorySaver
    except ImportError:  # 兼容旧版本模块路径
        from langgraph.checkpoint.memory import MemorySaver as InMemorySaver

    class GraphModel:
        def __init__(self) -> None:
            self.generate_prompts: list[str] = []

        async def ainvoke(self, messages):
            text = "\n".join(str(m.content) for m in messages)
            if "摘要助手" in text:
                return AIMessage(content="早期对话摘要")
            if "判断参考资料" in text:
                return AIMessage(content="YES")
            if "检索查询补全助手" in text:
                return AIMessage(content="历史查询")
            if "检索查询改写助手" in text:
                return AIMessage(content="改写查询")
            return AIMessage(content="YES")

        async def astream(self, messages):
            self.generate_prompts.append(
                "\n".join(str(m.content) for m in messages)
            )
            yield AIMessage(content="回答内容 [1]")

    model = GraphModel()
    fake_chunks = [
        {
            "dept_id": "context_smoke",
            "doc_id": "doc-1",
            "parent_id": "parent-1",
            "text": "子块内容",
            "parent_text": "参考资料甲",
            "score": 0.9,
        }
    ]

    async def run_graph():
        graph = build_agent_graph(InMemorySaver())
        config = {"configurable": {"thread_id": "graph-multi-turn"}}
        with patch.object(nodes, "get_llm", return_value=model), patch.object(
            nodes, "hybrid_search", return_value=fake_chunks
        ):
            for index in range(1, 10):
                await graph.ainvoke(
                    create_initial_state(f"历史问题{index}", "context_smoke"),
                    config=config,
                )
        snapshot = await graph.aget_state(config)
        return snapshot.values or {}

    values = run(run_graph())
    check(len(values.get("messages", [])) == 18, "9 轮应累计 18 条用户/助手消息")
    check(values.get("history_summarized_turns") == 2, "9 轮时应已摘要前 2 轮")
    check("早期对话摘要" in values.get("history_summary", ""), "摘要未跨轮保留")
    check(
        "更早对话摘要" in model.generate_prompts[-1],
        "后续轮次的生成 Prompt 应包含历史摘要",
    )
    check(
        "参考资料甲" in model.generate_prompts[-1],
        "生成 Prompt 应包含检索到的父块",
    )


def main() -> int:
    _configure_stdout()
    check(warm_up_tokenizer(), "分词器未就绪")
    check(count_tokens("") == 0, "空文本 Token 应为 0")
    check(count_tokens("年假") >= 1, "中文 Token 计数异常")

    test_default_settings()
    test_context_keeps_all_parents()
    test_generate_uses_all_contexts()
    test_history_split()
    test_clean_summary()
    test_summarize_rolling()
    test_condense_uses_summary_and_recent()
    test_generate_prompt_contains_history()
    test_generate_node_injects_history()
    test_conversation_char_count()
    test_window_limit_check_and_stream()
    test_timeout_partial_answer()
    test_timeout_degraded_excerpts()
    test_timeout_without_retrieval()
    test_assessment_skips_absent_evidence()
    test_abstain_returns_no_evidence()
    test_graph_multi_turn_summary_persistence()

    print(f"上下文治理自检通过：{checks} 项断言")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AssertionError as exc:
        print(f"\n自检失败：{exc}", file=sys.stderr)
        sys.exit(1)
