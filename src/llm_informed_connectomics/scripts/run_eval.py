"""
Script to generate LLM priors for an evaluation set of
connected and unconnected brain region pairs.
"""

import asyncio
from datetime import datetime, timezone
from pathlib import Path

import nest_asyncio
import pandas as pd

from llm_informed_connectomics.core.config import Config
from llm_informed_connectomics.core.processor import Processor
from llm_informed_connectomics.evaluation.eval_functions import (
    get_accuracy,
    get_eval_stats,
)


async def main() -> tuple[Path, Path]:
    """Main function to set up configuration and run evaluation."""
    """choose your prompt type, parcellation, and model below"""
    prompt_type = "minimal_prompt"
    parcellation = "DKT"
    api_type = "OpenaiAPI"
    model = "gpt-4o"

    results_path = (
        Path(__file__).parents[3] / "results" / "eval" / parcellation / prompt_type
    )
    eval_path = Path(__file__).parents[3] / "evals" / parcellation

    config = Config(
        api_type=api_type,
        model=model,
        regions_reversed=False,
        temperature=0,
        prompt_type=prompt_type,
        results_path=str(results_path),
    )

    processor = Processor(config)
    datetime_now = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    await processor.run_evaluation(eval_path, f"{datetime_now}")

    results_path_final = results_path / model / datetime_now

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
    eval_path, results_path = asyncio.run(main())
    df_standard, runs, standard_error_rates, accuracy = get_eval_results(
        eval_path, results_path
    )
    print("Evaluation completed. Accuracy: ", accuracy)
    df_standard.to_csv(results_path / "evaluation_results.csv")
