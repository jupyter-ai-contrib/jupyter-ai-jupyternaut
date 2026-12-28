"""
Tests for stopping a Jupyternaut response: the chat's stop button calls
`cancel_response()` (jupyterlab/jupyter-ai#1525), and `shutdown()` stops a reply
that is still running. A turn that ended without its tool results (stopped, or the
server went down) is closed in memory before the next message.
"""

import asyncio
import json
import logging
import os
import shlex
import signal
import sys
from types import SimpleNamespace

import pytest
from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from jupyter_ai_jupyternaut.jupyternaut.jupyternaut import JupyternautPersona
from jupyter_ai_jupyternaut.jupyternaut.toolkits.code_execution import bash

THREAD = {"configurable": {"thread_id": "chat-1"}}


class ScriptedChatModel(BaseChatModel):
    """Chat model that streams the given replies in order and records its inputs."""

    replies: list[AIMessage]
    inputs: list = []
    delay: float = 0.05

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.inputs.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=self.replies.pop(0))])

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        self.inputs.append(list(messages))
        reply = self.replies.pop(0)
        if reply.tool_calls:
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {"name": c["name"], "args": json.dumps(c["args"]), "id": c["id"], "index": i}
                        for i, c in enumerate(reply.tool_calls)
                    ],
                )
            )
            return
        for word in reply.content.split(" "):
            await asyncio.sleep(self.delay)
            yield ChatGenerationChunk(message=AIMessageChunk(content=word + " "))


def tool_call_reply(*calls: tuple[str, str]) -> AIMessage:
    """An assistant reply calling the given `(call_id, tool_name)` tools in parallel."""
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": {}, "id": call_id} for call_id, name in calls],
    )


def make_persona(replies: list[AIMessage], tools: list) -> JupyternautPersona:
    """A JupyternautPersona that runs a real LangChain agent on a scripted model."""
    persona = JupyternautPersona.__new__(JupyternautPersona)
    persona.log = logging.getLogger("test")
    persona.config_manager = object()
    persona.chat = SimpleNamespace(get_id=lambda: "chat-1")
    persona._resolve_model = lambda: ("scripted", {})
    persona.get_system_prompt = lambda model_id, message: "You are Jupyternaut."
    persona.sent = []
    persona.send_message = persona.sent.append
    persona.streamed = []

    async def stream_message(reply_stream):
        async for chunk in reply_stream:
            persona.streamed.append(chunk)

    persona.stream_message = stream_message
    persona.state = None
    persona.model = ScriptedChatModel(replies=list(replies), inputs=[])
    persona._memory_store = InMemorySaver()

    async def get_agent(model_id, model_args, system_prompt):
        return create_agent(
            persona.model,
            system_prompt=system_prompt,
            checkpointer=persona._memory_store,
            tools=tools,
            middleware=[persona._create_tool_error_handler()],
        )

    persona.get_agent = get_agent
    return persona


def user_message(body: str):
    return SimpleNamespace(body=body, sender="user", attachments=[])


def slow_tool_and_event():
    started = asyncio.Event()
    cancelled = asyncio.Event()

    @tool
    async def slow_tool() -> str:
        """A tool that takes a long time, like running a cell."""
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "done"

    return slow_tool, started, cancelled


@pytest.mark.asyncio
async def test_cancel_stops_a_running_tool_call():
    slow_tool, started, cancelled = slow_tool_and_event()
    persona = make_persona([tool_call_reply(("call-1", "slow_tool"))], [slow_tool])

    reply = asyncio.create_task(persona.process_message(user_message("run it")))
    await asyncio.wait_for(started.wait(), 5)
    await persona.cancel_response()

    await asyncio.wait_for(reply, 5)
    assert cancelled.is_set()
    assert persona.sent == []


@pytest.mark.asyncio
async def test_cancel_stops_streaming_text():
    persona = make_persona([AIMessage(content="word " * 400)], [])

    reply = asyncio.create_task(persona.process_message(user_message("write a lot")))

    async def some_text_streamed():
        while len(persona.streamed) < 5:
            await asyncio.sleep(0.01)

    await asyncio.wait_for(some_text_streamed(), 5)
    await persona.cancel_response()

    await asyncio.wait_for(reply, 5)
    streamed = len(persona.streamed)
    await asyncio.sleep(0.3)
    assert len(persona.streamed) == streamed < 400
    assert persona.sent == []


@pytest.mark.asyncio
async def test_cancel_closes_the_interrupted_tool_call_in_memory():
    """
    A stopped tool call gets a result in memory, so the next request does not
    carry a tool call without a result (OpenAI and Anthropic reject those).
    """
    slow_tool, started, cancelled = slow_tool_and_event()
    persona = make_persona(
        [tool_call_reply(("call-1", "slow_tool")), AIMessage(content="Sure.")],
        [slow_tool],
    )

    reply = asyncio.create_task(persona.process_message(user_message("run it")))
    await asyncio.wait_for(started.wait(), 5)
    await persona.cancel_response()
    await asyncio.wait_for(reply, 5)

    await asyncio.wait_for(persona.process_message(user_message("what happened?")), 5)

    follow_up_input = persona.model.inputs[-1]
    results = [m for m in follow_up_input if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in results] == ["call-1"]
    assert "did not finish" in results[0].content
    assert follow_up_input[-1].content == "what happened?"
    assert persona.sent == []


@pytest.mark.asyncio
async def test_cancel_keeps_the_result_of_a_parallel_tool_call_that_finished():
    """
    When the model calls tools in parallel and the user stops while one is still
    running, the tool call that already finished keeps its real result.
    """
    slow_tool, started, cancelled = slow_tool_and_event()

    @tool
    async def fast_tool() -> str:
        """A tool that returns right away."""
        return "fast result"

    persona = make_persona(
        [
            tool_call_reply(("call-fast", "fast_tool"), ("call-slow", "slow_tool")),
            AIMessage(content="Sure."),
        ],
        [fast_tool, slow_tool],
    )

    reply = asyncio.create_task(persona.process_message(user_message("run both")))
    await asyncio.wait_for(started.wait(), 5)
    agent = await persona.get_agent(model_id="scripted", model_args={}, system_prompt="")

    async def fast_result_saved():
        while True:
            state = await agent.aget_state(THREAD)
            if any(isinstance(m, ToolMessage) and m.tool_call_id == "call-fast" for m in state.values.get("messages", [])):
                return
            await asyncio.sleep(0.01)

    await asyncio.wait_for(fast_result_saved(), 5)
    await persona.cancel_response()
    await asyncio.wait_for(reply, 5)

    await asyncio.wait_for(persona.process_message(user_message("what happened?")), 5)

    follow_up_input = persona.model.inputs[-1]
    results = {m.tool_call_id: m.content for m in follow_up_input if isinstance(m, ToolMessage)}
    assert results["call-fast"] == "fast result"
    assert "did not finish" in results["call-slow"]
    assert follow_up_input[-1].content == "what happened?"


@pytest.mark.asyncio
async def test_a_stopped_call_is_closed_when_the_model_reuses_tool_call_ids():
    """Some providers number tool calls per response (call_0 in every step)."""
    slow_tool, started, cancelled = slow_tool_and_event()

    @tool
    async def fast_tool() -> str:
        """A tool that returns right away."""
        return "fast result"

    persona = make_persona(
        [
            tool_call_reply(("call_0", "fast_tool")),
            tool_call_reply(("call_0", "slow_tool")),
            AIMessage(content="Sure."),
        ],
        [fast_tool, slow_tool],
    )

    reply = asyncio.create_task(persona.process_message(user_message("run both, one after the other")))
    await asyncio.wait_for(started.wait(), 5)
    await persona.cancel_response()
    await asyncio.wait_for(reply, 5)

    await asyncio.wait_for(persona.process_message(user_message("what happened?")), 5)

    follow_up_input = persona.model.inputs[-1]
    last_call = max(i for i, m in enumerate(follow_up_input) if isinstance(m, AIMessage) and m.tool_calls)
    answer = follow_up_input[last_call + 1]
    assert isinstance(answer, ToolMessage) and "did not finish" in answer.content


@pytest.mark.asyncio
async def test_a_turn_interrupted_without_cleanup_is_closed_on_the_next_message():
    """
    If a turn dies without any of our cleanup running (the server is killed,
    or it shuts down mid tool call), its tool call is closed before the next
    request instead of breaking every later message in the chat.
    """
    slow_tool, started, cancelled = slow_tool_and_event()
    persona = make_persona(
        [tool_call_reply(("call-1", "slow_tool")), AIMessage(content="Sure.")],
        [slow_tool],
    )
    agent = await persona.get_agent(model_id="scripted", model_args={}, system_prompt="")

    async def run_turn_directly():
        stream = await agent.astream_events(
            {"messages": [{"role": "user", "content": "run it"}]}, THREAD, version="v3"
        )
        async for _ in stream:
            pass

    turn = asyncio.create_task(run_turn_directly())
    await asyncio.wait_for(started.wait(), 5)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn

    await asyncio.wait_for(persona.process_message(user_message("what happened?")), 5)

    follow_up_input = persona.model.inputs[-1]
    results = [m for m in follow_up_input if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in results] == ["call-1"]
    assert "did not finish" in results[0].content
    assert persona.sent == []


@pytest.mark.asyncio
async def test_shutdown_stops_a_running_reply():
    slow_tool, started, cancelled = slow_tool_and_event()
    persona = make_persona([tool_call_reply(("call-1", "slow_tool"))], [slow_tool])

    reply = asyncio.create_task(persona.process_message(user_message("run it")))
    await asyncio.wait_for(started.wait(), 5)
    await asyncio.wait_for(persona.shutdown(), 5)

    assert reply.done()
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_a_failing_memory_repair_does_not_break_the_reply():
    persona = make_persona([AIMessage(content="Sure.")], [])
    make_agent = persona.get_agent

    async def get_agent_with_broken_memory(**kwargs):
        agent = await make_agent(**kwargs)

        async def aget_state(*args, **kwargs):
            raise ValueError("memory store is closed")

        agent.aget_state = aget_state
        return agent

    persona.get_agent = get_agent_with_broken_memory

    await asyncio.wait_for(persona.process_message(user_message("hello")), 5)

    assert "".join(persona.streamed).strip() == "Sure."
    assert persona.sent == []


@pytest.mark.asyncio
async def test_cancel_response_without_a_response_does_nothing():
    persona = make_persona([], [])
    await persona.cancel_response()


@pytest.mark.asyncio
async def test_cancelling_the_message_task_still_propagates():
    """Cancellation that does not come from the stop button (e.g. server shutdown) is not swallowed."""
    slow_tool, started, cancelled = slow_tool_and_event()
    persona = make_persona([tool_call_reply(("call-1", "slow_tool"))], [slow_tool])

    reply = asyncio.create_task(persona.process_message(user_message("run it")))
    await asyncio.wait_for(started.wait(), 5)
    reply.cancel()

    with pytest.raises(asyncio.CancelledError):
        await reply


async def read_pid(pid_file) -> int:
    for _ in range(200):
        if pid_file.exists() and pid_file.read_text().strip():
            return int(pid_file.read_text())
        await asyncio.sleep(0.01)
    raise AssertionError(f"{pid_file} was not written")


async def assert_process_gone(pid: int) -> None:
    # A killed child of the killed command is reaped by init shortly after.
    for _ in range(200):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"process {pid} is still running")


@pytest.mark.asyncio
async def test_bash_stops_the_processes_the_command_started(tmp_path):
    pid_file = tmp_path / "child-pid"
    task = asyncio.create_task(bash(f"sh -c 'sleep 30 & echo $! > {pid_file}; wait'"))
    child = await read_pid(pid_file)

    task.cancel()
    try:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 3)
        await assert_process_gone(child)
    finally:
        try:
            os.kill(child, signal.SIGKILL)
        except ProcessLookupError:
            pass


@pytest.mark.asyncio
async def test_bash_stop_does_not_wait_for_a_process_that_left_the_group(tmp_path):
    """A daemon started in its own session keeps the output open; stopping must not wait for it."""
    pid_file = tmp_path / "escaped-pid"
    code = (
        "import subprocess, sys; "
        "p = subprocess.Popen(['sleep', '30'], start_new_session=True); "
        "open(sys.argv[1], 'w').write(str(p.pid)); p.wait()"
    )
    task = asyncio.create_task(bash(shlex.join([sys.executable, "-c", code, str(pid_file)])))
    escaped = await read_pid(pid_file)

    task.cancel()
    try:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
    finally:
        try:
            os.kill(escaped, signal.SIGKILL)
        except ProcessLookupError:
            pass


@pytest.mark.asyncio
async def test_bash_timeout_stops_the_processes_the_command_started(tmp_path):
    pid_file = tmp_path / "child-pid"
    result = await bash(f"sh -c 'sleep 30 & echo $! > {pid_file}; wait'", timeout=1)
    child = await read_pid(pid_file)
    try:
        assert "timed out" in result
        await assert_process_gone(child)
    finally:
        try:
            os.kill(child, signal.SIGKILL)
        except ProcessLookupError:
            pass


@pytest.mark.asyncio
async def test_bash_command_is_killed_when_cancelled(tmp_path):
    pid_file = tmp_path / "pid"
    task = asyncio.create_task(bash(f"sh -c 'echo $$ > {pid_file}; exec sleep 30'"))
    for _ in range(200):
        if pid_file.exists() and pid_file.read_text().strip():
            break
        await asyncio.sleep(0.01)
    pid = int(pid_file.read_text())

    task.cancel()
    try:
        with pytest.raises(asyncio.CancelledError):
            await task
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    finally:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
