"""Tests for setting Config options from the command line."""

import argparse
from pathlib import Path

import pytest

from llm_informed_connectomics import prompts as prompt_files
from llm_informed_connectomics.core.config import (
    PROMPT_TYPES,
    Config,
    add_config_arguments,
)


def make_parser(**kwargs) -> argparse.ArgumentParser:
    """Build a parser with only the config options."""
    return add_config_arguments(argparse.ArgumentParser(), **kwargs)


def test_defaults() -> None:
    """With no options, the defaults match Config's own defaults."""
    args = make_parser().parse_args([])
    assert args.api_type == "OpenaiAPI"
    assert args.model == "gpt-4o"
    assert args.temperature == 0
    assert args.prompt_type == "minimal_prompt"
    assert args.prompt_filename is None
    assert args.regions_reversed is False


def test_script_model_default() -> None:
    """A script can choose its own default model."""
    args = make_parser(model="gpt-4.1").parse_args([])
    assert args.model == "gpt-4.1"


def test_options_are_parsed() -> None:
    """Each option is read from the command line."""
    args = make_parser().parse_args(
        [
            "--api-type",
            "AnthropicAPI",
            "--model",
            "some-model",
            "--temperature",
            "0.5",
            "--prompt-type",
            "reasoning_prompt",
            "--regions-reversed",
        ]
    )
    assert args.api_type == "AnthropicAPI"
    assert args.model == "some-model"
    assert args.temperature == 0.5
    assert args.prompt_type == "reasoning_prompt"
    assert args.regions_reversed is True


def test_invalid_choice_rejected() -> None:
    """An unknown API or prompt type is an error."""
    with pytest.raises(SystemExit):
        make_parser().parse_args(["--api-type", "NotAnAPI"])
    with pytest.raises(SystemExit):
        make_parser().parse_args(["--prompt-type", "not_a_prompt"])


def test_not_reversible() -> None:
    """--regions-reversed can be left out for scripts that run both orders."""
    parser = make_parser(reversible=False)
    with pytest.raises(SystemExit):
        parser.parse_args(["--regions-reversed"])


def test_from_args(monkeypatch) -> None:
    """Config.from_args uses the parsed options, and keyword overrides win."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    args = make_parser().parse_args(["--model", "some-model", "--temperature", "0.7"])
    config = Config.from_args(args, results_path="results", repeats=5)
    assert config.model == "some-model"
    assert config.temperature == 0.7
    assert config.repeats == 5
    assert str(config.results_path) == "results"
    assert config.prompt_file.name == "minimal_prompt.json"


@pytest.mark.parametrize("prompt_type", PROMPT_TYPES)
def test_every_prompt_type_loads(monkeypatch, prompt_type) -> None:
    """Every built-in prompt type has a prompt file."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    args = make_parser().parse_args(["--prompt-type", prompt_type])
    config = Config.from_args(args)
    assert config.prompt_file.name == f"{prompt_type}.json"
    assert "conversation" in config.prompts


@pytest.mark.parametrize("prompt_type", PROMPT_TYPES)
def test_upv_prompt_file(monkeypatch, prompt_type) -> None:
    """Each prompt type's UPV file can be used with --prompt-filename."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    upv_file = Path(prompt_files.__file__).parent / f"{prompt_type}_UPV.json"
    args = make_parser().parse_args(
        ["--prompt-type", prompt_type, "--prompt-filename", str(upv_file)]
    )
    config = Config.from_args(args)
    standard = Config(prompt_type=prompt_type).prompts["conversation"]
    upv = config.prompts["conversation"]
    assert config.prompt_type == prompt_type
    assert config.prompt_file == upv_file
    # same conversation structure, so the same prompt method can run it
    assert [m["role"] for m in upv] == [m["role"] for m in standard]
    assert upv != standard
