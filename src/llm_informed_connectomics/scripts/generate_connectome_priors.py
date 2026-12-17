"""
Script to generate LLM priors for an evaluation set of
connected and unconnected brain region pairs.
"""

import asyncio
from datetime import datetime, timezone
from pathlib import Path

import nest_asyncio
import numpy as np
import pandas as pd

from llm_informed_connectomics.core.config import Config
from llm_informed_connectomics.core.processor import Processor
from llm_informed_connectomics.utils.connectome import jsons_to_probabilistic_connectome


async def main() -> None:
    """Main function to generate priors for all region pairs in a parcellation"""
    """choose your prompt type, parcellation, and model below"""
    prompt_type = "minimal_prompt"
    parcellation = "test_labels"
    api_type = "OpenaiAPI"
    model = "gpt-4o"

    results_path = (
        Path(__file__).parents[3]
        / "results"
        / "connectome"
        / parcellation
        / prompt_type
    )

    parcellation_list = (
        Path(__file__).parents[3] / "parcellations" / f"{parcellation}.csv"
    )
    df = pd.read_csv(parcellation_list)
    region_list = list(df["label"])

    config = Config(
        api_type=api_type,
        model=model,
        regions_reversed=False,
        temperature=0,
        prompt_type=prompt_type,
        results_path=str(results_path),
    )

    # run minimal prompt with region pairs in both orders
    processor = Processor(config)
    datetime_now = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    await processor.run_connectome(
        parcellation_list, f"{datetime_now}_forward", bilateral=True
    )

    config.regions_reversed = True
    processor = Processor(config)
    await processor.run_connectome(
        parcellation_list, f"{datetime_now}_backward", bilateral=True
    )

    # combine the results from both runs into a single connectome
    jsons_to_probabilistic_connectome(
        results_path / model / f"{datetime_now}_forward", region_list
    )

    jsons_to_probabilistic_connectome(
        results_path / model / f"{datetime_now}_backward", region_list
    )

    forward = np.load(
        results_path / model / f"{datetime_now}_forward" / "connectome.npy"
    )
    backward = np.load(
        results_path / model / f"{datetime_now}_backward" / "connectome.npy"
    )
    averaged = np.nanmean(np.array([forward, backward]), axis=0)

    # make a new folder for the averaged results
    (results_path / model / f"{datetime_now}_averaged").mkdir(
        parents=True, exist_ok=True
    )
    np.save(
        results_path / model / f"{datetime_now}_averaged" / "connectome.npy", averaged
    )


if __name__ == "__main__":
    nest_asyncio.apply()
    asyncio.run(main())
