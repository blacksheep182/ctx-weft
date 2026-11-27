"""Reasoning survives assistant memory writes and reaches the next wire request."""

# ruff: noqa: RUF001 -- Preserve the mocked model's Chinese output verbatim.

import json
from dataclasses import replace

import httpx
import pytest

from ctx_weft.core.assembler.builder import compile_history
from ctx_weft.core.loop.llm_gateway import legalize_messages
from ctx_weft.core.loop.steps.act import ActStep, _commit_interrupted_partial
from ctx_weft.protocols import LLMMessage, LLMRequest, MemoryScope, load_records
from ctx_weft.providers.llm.adapters.openai_compatible import OpenAICompatibleAdapter
from ctx_weft.providers.memory.in_memory import InMemoryMemoryProvider
from ctx_weft.providers.memory.sql import open_sqlite_memory
from tests.integration.test_interactive_task import _act_state_ctx
from tests.integration.test_minimal_loop import InlineAgentTemplateProvider, make_runtime
from tests.unit.test_collected_llm_stream import body_for

REASONING = "先核对，再回答。"


@pytest.fixture(params=["memory", "sqlite"])
async def memory(request, tmp_path):
    if request.param == "memory":
        yield InMemoryMemoryProvider()
    else:
        async with open_sqlite_memory(tmp_path / "memory.db") as provider:
            yield provider


@pytest.mark.parametrize("runtime_persistence", [False, True])
async def test_act_saves_reasoning_and_history_sends_it_again(memory, runtime_persistence):
    requests = []

    class RecordingAdapter(OpenAICompatibleAdapter):
        def _make_client(self):
            def respond(request):
                requests.append(json.loads(request.content))
                return httpx.Response(200, content=body_for("openai"))

            return httpx.AsyncClient(transport=httpx.MockTransport(respond))

    adapter = RecordingAdapter(api_key="offline")
    state, ctx, *_ = _act_state_ctx(True, adapter)
    ctx.memory = memory
    if runtime_persistence:
        runtime = make_runtime(agent_provider=InlineAgentTemplateProvider())
        runtime.providers.register_memory(memory)
        ctx.event_bus = runtime.event_bus
        ctx.persist_assistant_turn = runtime._persist_assistant_turn
    try:
        await ActStep().execute(state, ctx)
        records = await load_records(memory, state.scope, MemoryScope.TASK, ctx.provider_ctx)
        reply, = [record for record in records if record.role == "assistant"]
        assert reply.content == "您好，答案是42。"
        assert reply.metadata["reasoning"] == REASONING
        assert "provider_state" not in reply.metadata

        history = compile_history([reply], task_id=state.task.id, token_counter=len)
        assert history.messages[0].reasoning_content == REASONING
        without_reasoning = replace(reply, metadata={
            key: value for key, value in reply.metadata.items() if key != "reasoning"})
        assert history.token_count > compile_history(
            [without_reasoning], task_id=state.task.id, token_counter=len).token_count
        messages = legalize_messages([
            LLMMessage("user", "original question"), *history.messages,
            LLMMessage("user", "continue"),
        ])
        async for _ in adapter.complete(LLMRequest("mock", "", messages)):
            pass
        assert requests[-1]["messages"][1]["reasoning_content"] == REASONING
    finally:
        await adapter._client.aclose()


async def test_interrupted_reasoning_is_restored_without_becoming_body(memory):
    state, ctx, *_ = _act_state_ctx(True, None)
    ctx.memory = memory
    await _commit_interrupted_partial(state, ctx, "partial answer", REASONING, 1)
    records = await load_records(memory, state.scope, MemoryScope.TASK, ctx.provider_ctx)
    reply, = records
    assert reply.metadata["reasoning"] == REASONING
    assert reply.metadata["interrupted"] is True
    message, = compile_history(records, task_id=state.task.id).messages
    assert message.reasoning_content == REASONING
    assert REASONING not in message.content
