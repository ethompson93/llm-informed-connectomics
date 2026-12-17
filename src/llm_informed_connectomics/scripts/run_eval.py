"""
Script to generate LLM priors for an evaluation set of
connected and unconnected brain region pairs.
"""

import argparse
import asyncio
from datetime import datetime, timezone
from pathlib import Path

import nest_asyncio
import pandas as pd

from llm_informed_connectomics.core.config import Config, add_config_arguments
from llm_informed_connectomics.core.processor import Processor
from llm_informed_connectomics.evaluation.eval_functions import (
    get_accuracy,
    get_eval_stats,
)

REPO_ROOT = Path(__file__).parents[3]


def parse_args(argv=None) -> argparse.Namespace:
    """Parse command-line options for the evaluation run."""
    parser = argparse.ArgumentParser(
        description="Query an LLM for every region pair in an evaluation set "
        "and report its accuracy.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--parcellation",
        default="DKT",
        help="evaluation set to use, a folder name in evals/ (e.g. DKT, HCP_MMP)",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "results" / "eval",
        help="root folder for results; runs are saved under "
        "<results-dir>/<parcellation>/<prompt-type>/<model>/<timestamp>",
    )
    add_config_arguments(parser, model="gpt-4o")
    return parser.parse_args(argv)


async def main(args: argparse.Namespace) -> tuple[Path, Path]:
    """Main function to set up configuration and run evaluation."""
    results_path = args.results_dir / args.parcellation / args.prompt_type
    eval_path = REPO_ROOT / "evals" / args.parcellation

    config = Config.from_args(args, results_path=str(results_path))

    processor = Processor(config)
    datetime_now = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    await processor.run_evaluation(eval_path, f"{datetime_now}")

    results_path_final = results_path / args.model / datetime_now

    return eval_path, results_path_final


def get_eval_results(eval_path, results_path) -> tuple[pd.DataFrame, int, dict, float]:
    """Evaluate the LLM results against the connections in the evaluation set"""
    # get the evaluation results
    top_connections_atlas = pd.read_csv(eval_path / "top_connections.csv", index_col=0)
    non_connections_atlas = pd.read_csv(eval_path / "non_connections.csv", index_col=0)

    top_connections_llm = list(results_path.glob("top_connections"))
    non_connections_llm = list(results_path.glob("non_connections"))
    # get evaluation statistics
    df_standard, runs, standard_error_rates = get_eval_stats(
        top_connections_llm,
        non_connections_llm,
        top_connections_atlas,
        non_connections_atlas,
    )
    accuracy = get_accuracy(df_standard)
    return df_standard, runs, standard_error_rates, accuracy


if __name__ == "__main__":
    nest_asyncio.apply()
    eval_path, results_path = asyncio.run(main(parse_args()))
    df_standard, runs, standard_error_rates, accuracy = get_eval_results(
        eval_path, results_path
    )
    print("Evaluation completed. Accuracy: ", accuracy)
    df_standard.to_csv(results_path / "evaluation_results.csv")
