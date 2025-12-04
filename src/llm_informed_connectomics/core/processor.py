"""Processor class to run evaluations and connectome-prior generation using LLMs."""

from pathlib import Path

import pandas as pd
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from llm_informed_connectomics.api.api_functions import process_region_pairs
from llm_informed_connectomics.core.prompt_runner import PromptRunner
from llm_informed_connectomics.utils.utils import get_pairs_from_eval, get_region_pairs


class Processor:
    """Processor class to run evaluations and generate connectome priors."""

    def __init__(self, config) -> None:
        self.config = config
        self.prompt_runner = PromptRunner(config, config.api)

    @retry(
        wait=wait_random_exponential(min=1, max=60),
        stop=stop_after_attempt(6),
        retry=retry_if_exception_type(IndexError),
    )
    async def run_evaluation(self, eval_dir, timestamp, **optional_args) -> None:
        """Runs the evaluation for all region pairs in the evaluation set"""
        for eval_set in ["non_connections", "top_connections"]:
            results_dir = (
                self.config.results_path / self.config.model / timestamp / eval_set
            )
            results_dir.mkdir(parents=True, exist_ok=True)

            eval_list = pd.read_csv(
                eval_dir / f"{eval_set}.csv",
                index_col=0,
            )
            all_region_pairs = get_pairs_from_eval(eval_list)
            if self.config.reversed:
                # reverse ordering
                all_region_pairs = [pair[::-1] for pair in all_region_pairs]

            await process_region_pairs(
                self.prompt_runner.run_prompt,
                all_region_pairs,
                10,
                str(results_dir),
                **optional_args,
            )
            config_dir = results_dir / ".."
            config_dir = config_dir.resolve()
            self.config.save_params(config_dir)

    async def run_connectome(self, timestamp, *, bilateral: bool = False) -> None:
        """Get an output for each pair of regions in the connectome"""
        results_dir = self.config.results_path / self.config.model / timestamp
        results_dir.mkdir(parents=True, exist_ok=True)

        parcellation_list = (
            Path(__file__).parents[1]
            / "parcellations"
            / f"{self.config.parcellation}.csv"
        )

        parc_list = pd.read_csv(parcellation_list)
        if bilateral is False:
            region_list = list(set(parc_list["label"].apply(lambda x: x.split("_")[0])))
        else:
            region_list = parc_list["label"].to_list()
        all_region_pairs = get_region_pairs(region_list)

        if self.config.reversed:
            all_region_pairs = [pair[::-1] for pair in all_region_pairs]

        await process_region_pairs(
            self.prompt_runner.run_prompt, all_region_pairs, 10, str(results_dir)
        )
        config_dir = results_dir / ".."
        config_dir = config_dir.resolve()
        self.config.save_params(config_dir)

    async def run_pairs(self, region_list_path, timestamp, **optional_args) -> None:
        """Runs the evaluation for all region pairs in a list"""
        results_dir = self.config.results_path / self.config.model / timestamp
        results_dir.mkdir(parents=True, exist_ok=True)

        region_pair_list = pd.read_csv(
            region_list_path,
            index_col=0,
        )
        all_region_pairs = get_pairs_from_eval(region_pair_list)
        if self.config.reversed:
            # reverse ordering
            all_region_pairs = [pair[::-1] for pair in all_region_pairs]

        await process_region_pairs(
            self.prompt_runner.run_prompt,
            all_region_pairs,
            10,
            str(results_dir),
            **optional_args,
        )

        self.config.save_params(results_dir)
