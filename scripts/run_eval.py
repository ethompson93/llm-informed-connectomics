"""
Script to generate LLM priors for an evaluation set of
connected and unconnected brain region pairs.
"""

import asyncio
from datetime import datetime, timezone
from pathlib import Path

import nest_asyncio

from llm_informed_connectomics.core.config import Config
from llm_informed_connectomics.core.processor import Processor


async def main() -> None:
    """Main function to set up configuration and run evaluation."""
    prompt_type = "minimal_prompt"
    parcellation = "DKT"
    results_path = (
        Path(__file__).parents[1] / "results" / "eval" / parcellation / prompt_type
    )
    eval_path = Path(__file__).parents[1] / "evals" / parcellation

    config = Config(
        api_type="OpenaiAPI",
        model="gpt-4-0125-preview",
        regions_reversed=False,
        temperature=0,
        prompt_type=prompt_type,
        results_path=str(results_path),
    )

    processor = Processor(config)
    datetime_now = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    await processor.run_evaluation(eval_path, f"{datetime_now}")


if __name__ == "__main__":
    nest_asyncio.apply()
    asyncio.run(main())
