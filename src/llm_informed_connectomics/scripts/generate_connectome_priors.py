"""
Script to generate LLM priors for all unique pairs of regions in a parcellation,
in both region orders, and save the averaged connectome prior.
"""

import argparse
import asyncio
from datetime import datetime, timezone
from pathlib import Path

import nest_asyncio
import numpy as np
import pandas as pd

from llm_informed_connectomics.core.config import Config, add_config_arguments
from llm_informed_connectomics.core.processor import Processor
from llm_informed_connectomics.utils.connectome import jsons_to_probabilistic_connectome

REPO_ROOT = Path(__file__).parents[3]


def parse_args(argv=None) -> argparse.Namespace:
    """Parse command-line options for the connectome run."""
    parser = argparse.ArgumentParser(
        description="Query an LLM for every pair of regions in a parcellation, "
        "in both region orders, and save the averaged connectome prior.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--parcellation",
        default="test_labels",
        help="parcellation to use, a CSV name in parcellations/ without .csv "
        "(e.g. DesikanKilliany)",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "results" / "connectome",
        help="root folder for results; runs are saved under "
        "<results-dir>/<parcellation>/<prompt-type>/<model>/",
    )
    # both region orders are always run, so --regions-reversed is not offered
    add_config_arguments(parser, model="gpt-4o", reversible=False)
    return parser.parse_args(argv)


async def main(args: argparse.Namespace) -> None:
    """Main function to generate priors for all region pairs in a parcellation"""
    model = args.model
    results_path = args.results_dir / args.parcellation / args.prompt_type

    parcellation_list = REPO_ROOT / "parcellations" / f"{args.parcellation}.csv"
    df = pd.read_csv(parcellation_list)
    region_list = list(df["label"])

    config = Config.from_args(args, results_path=str(results_path))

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
    asyncio.run(main(parse_args()))
