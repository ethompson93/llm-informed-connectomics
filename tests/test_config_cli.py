"""Tests for setting Config options from the command line."""

import argparse

import pytest

from llm_informed_connectomics.core.config import Config, add_config_arguments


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
