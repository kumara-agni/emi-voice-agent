"""A scripted stand-in for the LLM, so agent logic can be tested offline."""

from __future__ import annotations

import json
import uuid
from collections import deque
from dataclasses import dataclass, field

from livekit.agents import APIConnectOptions, llm


@dataclass
class Call:
    """One tool call the fake model makes."""

    name: str
    args: dict = field(default_factory=dict)


Step = str | Call | list[Call]


class ScriptedLLM(llm.LLM):
    """Answers each chat() with the next scripted step: text or tool calls."""

    def __init__(self, steps: list[Step]) -> None:
        super().__init__()
        self.steps: deque[Step] = deque(steps)
        self.contexts: list[llm.ChatContext] = []

    def chat(self, *, chat_ctx, tools=None, conn_options=APIConnectOptions(), **kwargs):
        self.contexts.append(chat_ctx.copy())
        step = self.steps.popleft() if self.steps else ""
        return _Stream(self, step, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options)


class _Stream(llm.LLMStream):
    def __init__(self, owner, step: Step, **kw) -> None:
        super().__init__(owner, **kw)
        self._step = step

    async def _run(self) -> None:
        rid = uuid.uuid4().hex[:8]
        step = self._step
        if isinstance(step, str):
            if step:
                self._event_ch.send_nowait(
                    llm.ChatChunk(id=rid, delta=llm.ChoiceDelta(role="assistant", content=step))
                )
            return
        calls = [step] if isinstance(step, Call) else step
        self._event_ch.send_nowait(
            llm.ChatChunk(
                id=rid,
                delta=llm.ChoiceDelta(
                    role="assistant",
                    tool_calls=[
                        llm.FunctionToolCall(
                            name=c.name, arguments=json.dumps(c.args), call_id=f"call_{uuid.uuid4().hex[:6]}"
                        )
                        for c in calls
                    ],
                ),
            )
        )
