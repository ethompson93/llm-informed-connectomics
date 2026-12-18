"""Tests for choosing which prompt method a PromptRunner runs."""

import asyncio
from types import SimpleNamespace

import pytest

from llm_informed_connectomics.core.config import PROMPT_TYPES
from llm_informed_connectomics.core.prompt_runner import PromptRunner


@pytest.mark.parametrize("prompt_type", PROMPT_TYPES)
def test_run_prompt_dispatch(monkeypatch, prompt_type) -> None:
    """Each prompt type runs the method of the same name."""
    called = []

    async def fake(_self, pair) -> str:
        called.append(pair)
        return "ok"

    monkeypatch.setattr(PromptRunner, prompt_type, fake)
    runner = PromptRunner(SimpleNamespace(prompt_type=prompt_type), api=None)

    assert asyncio.run(runner.run_prompt(("a", "b"))) == "ok"
    assert called == [("a", "b")]
