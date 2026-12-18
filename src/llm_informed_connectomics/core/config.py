"""
Configuration class for generation of LLM priors.
Handles loading prompts and setting API parameters.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from llm_informed_connectomics.api.api_methods import AnthropicAPI, GroqAPI, OpenaiAPI

if TYPE_CHECKING:
    import argparse

API_TYPES = ("OpenaiAPI", "AnthropicAPI", "GroqAPI")
PROMPT_TYPES = ("minimal_prompt", "reasoning_prompt", "chain_of_thought_prompt")


def add_config_arguments(
    parser: argparse.ArgumentParser,
    *,
    model: str = "gpt-4o",
    reversible: bool = True,
) -> argparse.ArgumentParser:
    """
    Add command-line options for the Config settings to a parser.

    Args:
        parser: The parser to add the options to.
        model: Default model name for this script.
        reversible: Whether to offer the --regions-reversed option.

    Returns:
        The same parser, for chaining.

    """
    group = parser.add_argument_group("LLM configuration")
    group.add_argument(
        "--api-type",
        choices=API_TYPES,
        default="OpenaiAPI",
        help="LLM provider to query (default: %(default)s)",
    )
    group.add_argument(
        "--model",
        default=model,
        help="model name to query (default: %(default)s)",
    )
    group.add_argument(
        "--temperature",
        type=float,
        default=0,
        help="sampling temperature; ignored for AnthropicAPI (default: %(default)s)",
    )
    group.add_argument(
        "--prompt-type",
        choices=PROMPT_TYPES,
        default="minimal_prompt",
        help="built-in prompting strategy (default: %(default)s)",
    )
    group.add_argument(
        "--prompt-filename",
        default=None,
        help="path to a JSON file of custom prompts, used instead of the "
        "built-in prompts for --prompt-type",
    )
    if reversible:
        group.add_argument(
            "--regions-reversed",
            action="store_true",
            help="ask about each region pair in reverse order",
        )
    return parser


class Config:
    """Configuration class to handle prompts and API parameters."""

    def __init__(
        self,
        *,
        api_type="OpenaiAPI",  # options: OpenaiAPI, AnthropicAPI, GroqAPI
        model="gpt-4o",
        temperature=0,
        repeats=1,
        regions_reversed: bool = False,  # whether to reverse the order of region pairs
        prompt_type="minimal_prompt",
        # options: minimal_prompt, reasoning_prompt, chain_of_thought_prompt
        prompt_filename=None,
        # if provided, use this file instead of built-in prompts
        results_path=None,
    ) -> None:
        self.api_type = api_type
        self.model = model
        self.temperature = temperature
        self.repeats = repeats
        self.regions_reversed = regions_reversed
        self.prompt_type = prompt_type
        self.results_path = Path(results_path) if results_path else None

        if prompt_filename is not None:  # if path provided, use the user prompt
            self.prompt_file: Path = Path(prompt_filename)
        else:
            self.prompt_file = (
                Path(__file__).parents[1] / "prompts" / f"{self.prompt_type}.json"
            )

        self.prompts = self.load_prompts()
        self.api = self.get_api()

    @classmethod
    def from_args(cls, args: argparse.Namespace, **overrides) -> Config:
        """
        Build a Config from options parsed by a parser that used
        add_config_arguments. Keyword arguments override parsed values.
        """
        params = {
            "api_type": args.api_type,
            "model": args.model,
            "temperature": args.temperature,
            "regions_reversed": getattr(args, "regions_reversed", False),
            "prompt_type": args.prompt_type,
            "prompt_filename": args.prompt_filename,
        }
        params.update(overrides)
        return cls(**params)

    def load_prompts(self) -> dict:
        """Loads the prompt json file."""
        with self.prompt_file.open(encoding="utf-8") as file:
            return json.load(file)

    def save_params(self, results_dir) -> None:
        """Saves the hyperparameters used for this run."""
        hyperparameters = {
            "model": self.model,
            "temperature": self.temperature,
            "user prompts": self.prompts,
            "reversed": self.regions_reversed,
        }
        with Path.open(
            results_dir / "hyperparameters.json", "w", encoding="utf-8"
        ) as file:
            json.dump(hyperparameters, file, indent=4)

    def get_api(self) -> object:
        """Returns the API object based on the api_type."""
        if self.api_type == "OpenaiAPI":
            return OpenaiAPI(self)
        if self.api_type == "AnthropicAPI":
            return AnthropicAPI(self)
        if self.api_type == "GroqAPI":
            return GroqAPI(self)
        msg = f"Unknown API type: {self.api_type}"
        raise ValueError(msg)
