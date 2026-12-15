"""The GenAI spans of an agent run (agents/loop.py, model.py): invoke_agent, one cycle per model call, chat with its token usage, execute_tool, and
the conversation and the customer on every one. No database, no network, no waits."""
import asyncio

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode

from fakeco import config, faults, telemetry
from fakeco.agents import loop, tools
from fakeco.agents.loop import ToolResult
from fakeco.model import jd

BASE = {"gen_ai.conversation.id": "conv-1", "gen_ai.provider.name": "anthropic", "app.customer.id": "CUS-0001", "app.customer.name": "Dana Ruiz"}
QUESTION = "Check ticket TKT-7F3A9C21"
AGENT = "invoke_agent TicketSpecialist"


async def ticket_found(name, args):
    r = {"id": args["ticket_id"], "kind": "transfer", "state": "completed"}
    return ToolResult(jd(r), data=r)


async def ticket_missing(name, args):
    return ToolResult("NotFoundError: no ticket TKT-7F3A9C21", error=("NotFoundError", "no ticket TKT-7F3A9C21"))


@pytest.fixture
def ticket_run(monkeypatch):
    """Runs TicketSpecialist on QUESTION with a backend; returns (the result, the finished spans)."""
    exporter, tp = InMemorySpanExporter(), TracerProvider()
    tp.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(telemetry, "tracer", lambda: tp.get_tracer("fakeco"))
    monkeypatch.setenv("FAKECO_MODEL_SPEED", "0")

    async def no_faults(name):
        return None
    monkeypatch.setattr(faults, "get", no_faults)

    def go(backend=ticket_found):
        monkeypatch.setattr(tools, "backend", backend)
        res = asyncio.run(loop.run(tools.specialist("ticket-specialist"), [{"role": "user", "content": QUESTION}], BASE))
        return res, exporter.get_finished_spans()
    return go


def named(spans, name):
    return sorted((s for s in spans if s.name == name), key=lambda s: s.start_time)


def test_a_run_is_an_agent_span_with_a_cycle_per_model_call(ticket_run):
    res, spans = ticket_run()
    assert res.outcome == "ok" and res.used == ["check_ticket"]
    model = config.model_for("TicketSpecialist")
    [agent], cycles, chats, [tool] = named(spans, AGENT), named(spans, "execute_event_loop_cycle"), named(spans, f"chat {model}"), named(spans, "execute_tool check_ticket")
    assert len(cycles) == len(chats) == 2   # ask for the ticket, then answer
    assert res.span_context.span_id == agent.context.span_id
    assert [c.parent.span_id for c in cycles] == [agent.context.span_id] * 2
    assert [c.parent.span_id for c in chats] == [c.context.span_id for c in cycles] and tool.parent.span_id == cycles[0].context.span_id
    assert agent.attributes["gen_ai.operation.name"] == "invoke_agent" and agent.attributes["app.agent.outcome"] == "ok"
    assert agent.status.status_code != StatusCode.ERROR and "gen_ai.usage.input_tokens" not in agent.attributes
    for c in chats:
        a = c.attributes
        assert c.kind == SpanKind.CLIENT and a["gen_ai.operation.name"] == "chat" and a["gen_ai.request.model"] == a["gen_ai.response.model"] == model
        assert a["gen_ai.usage.input_tokens"] > 0 and a["gen_ai.usage.output_tokens"] > 0
    assert [tuple(c.attributes["gen_ai.response.finish_reasons"]) for c in chats] == [("tool_use",), ("end_turn",)]
    assert tool.attributes["gen_ai.operation.name"] == "execute_tool" and tool.attributes["gen_ai.tool.call.id"].startswith("toolu_")
    for s in [agent, *cycles, *chats, tool]:
        assert s.attributes["gen_ai.agent.name"] == "TicketSpecialist"
        assert s.attributes["gen_ai.conversation.id"] == "conv-1" and s.attributes["app.customer.id"] == "CUS-0001"


def test_a_failed_tool_fails_its_span_but_not_the_run(ticket_run):
    res, spans = ticket_run(ticket_missing)
    [agent], [tool] = named(spans, AGENT), named(spans, "execute_tool check_ticket")
    assert tool.status.status_code == StatusCode.ERROR and tool.attributes["error.type"] == "NotFoundError"
    assert agent.status.status_code != StatusCode.ERROR and agent.attributes["app.agent.outcome"] == res.outcome == "ok"


def test_a_rejected_model_call_fails_its_span_and_the_run(ticket_run, monkeypatch):
    monkeypatch.setattr(config, "CONTEXT_LIMIT_TOKENS", 10)   # every request is too long
    res, spans = ticket_run()
    assert res.outcome == "context_overflow" and res.error[0] == "ContextWindowExceededError"
    [agent], [chat] = named(spans, AGENT), named(spans, f"chat {config.model_for('TicketSpecialist')}")
    for s in (agent, chat):
        assert s.status.status_code == StatusCode.ERROR and s.attributes["error.type"] == "ContextWindowExceededError"
    assert "gen_ai.usage.input_tokens" not in chat.attributes and agent.attributes["app.agent.outcome"] == "context_overflow"
