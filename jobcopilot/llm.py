"""LLM setup.

`get_llm` returns a Groq model for real use. `ScriptedLLM` replays a fixed list of
steps. It exists so the agent loop and the tools can be
run and tested without a key.
"""
import os
from typing import Any, List, Sequence

from llama_index.core.base.llms.types import (
    ChatMessage,
    ChatResponse,
    CompletionResponse,
    LLMMetadata,
    MessageRole,
)
from llama_index.core.llms.function_calling import FunctionCallingLLM
from llama_index.core.llms.llm import ToolSelection
from pydantic import Field


class ScriptedLLM(FunctionCallingLLM):
    steps: List[dict] = Field(default_factory=list)
    cursor: int = 0

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(is_function_calling_model=True, model_name="scripted")

    def _next(self) -> ChatResponse:
        step = self.steps[min(self.cursor, len(self.steps) - 1)]
        self.cursor += 1
        calls = []
        if "call" in step:
            calls = [{"name": step["call"], "args": step.get("args", {})}]
        msg = ChatMessage(
            role=MessageRole.ASSISTANT,
            content=step.get("say", ""),
            additional_kwargs={"scripted_calls": calls},
        )
        return ChatResponse(message=msg, raw={"scripted": True})

    def _prepare_chat_with_tools(self, tools, user_msg=None, chat_history=None, **kw):
        return {"messages": chat_history or []}

    def get_tool_calls_from_response(self, response, error_on_no_tool_call=True, **kw):
        calls = response.message.additional_kwargs.get("scripted_calls", [])
        return [
            ToolSelection(tool_id=f"call_{self.cursor}_{i}", tool_name=c["name"], tool_kwargs=c["args"])
            for i, c in enumerate(calls)
        ]

    def chat(self, messages: Sequence[ChatMessage], **kw: Any) -> ChatResponse:
        return self._next()

    async def achat(self, messages: Sequence[ChatMessage], **kw: Any) -> ChatResponse:
        return self._next()

    def stream_chat(self, messages, **kw):
        yield self._next()

    async def astream_chat(self, messages, **kw):
        async def gen():
            yield self._next()

        return gen()

    def complete(self, prompt, formatted=False, **kw):
        return CompletionResponse(text=self._next().message.content or "")

    async def acomplete(self, prompt, formatted=False, **kw):
        return self.complete(prompt)

    def stream_complete(self, prompt, formatted=False, **kw):
        yield self.complete(prompt)

    async def astream_complete(self, prompt, formatted=False, **kw):
        async def gen():
            yield self.complete(prompt)

        return gen()


def get_llm(provider: str = "groq"):
    if provider == "groq":
        from llama_index.llms.groq import Groq

        key = os.environ.get("GROQ_API_KEY")
        if not key:
            raise SystemExit("Set GROQ_API_KEY (free key from console.groq.com) or use --demo.")
        return Groq(model=os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile"), api_key=key)
    raise SystemExit(f"Unknown provider: {provider}")
