"""API functions for LLM informed connectomics project."""

import asyncio

from anthropic import Anthropic
from groq import Groq
from openai import OpenAI

from llm_informed_connectomics.utils.utils import batch_list, save_result_to_json


async def process_region_pairs(
    connection_function, all_region_pairs, batch_size, results_dir, **optional_args
) -> None:
    """
    Batches through the input region list and makes the API call.
    Results are saved in json format.
    """

    async def inner_batch_process() -> None:
        for region_pairs in batch_list(all_region_pairs, batch_size=batch_size):
            # Run the gpt calls for each pair of regions, save the results as json
            res = await asyncio.gather(
                *[connection_function(p, **optional_args) for p in region_pairs]
            )
            for i, pair in enumerate(region_pairs):
                save_result_to_json(res[i], pair, results_dir)

    await inner_batch_process()


def get_completion_sync(
    messages: list[dict[str, str]],
    model: str = "gpt-4o",
    max_tokens=500,
    temperature=0,
    stop=None,
    seed=123,
    tools=None,
    logprobs=None,  # whether to return log probabilities of the output tokens or not.
    top_logprobs=None,
    client=None,
) -> str:
    """Returns chat completion from message inputs"""
    if client is None:
        client = OpenAI()

    params = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stop": stop,
        "seed": seed,
        "logprobs": logprobs,
        "top_logprobs": top_logprobs,
    }
    if tools:
        params["tools"] = tools

    if isinstance(client, OpenAI | Groq):
        return client.chat.completions.create(**params)

    if isinstance(client, Anthropic):
        del params["logprobs"]
        del params["top_logprobs"]
        del params["stop"]
        del params["seed"]
        return client.messages.create(**params)
    msg = "client must be either OpenAI or Anthropic object"
    raise ValueError(msg)
