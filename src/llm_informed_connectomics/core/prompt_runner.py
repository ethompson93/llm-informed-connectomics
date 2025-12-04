"""Prompt runner for sending prompts to LLM APIs and handling responses."""

import json

from llm_informed_connectomics.utils.utils import insert_regions, update_message


class PromptRunner:
    """Class to run prompts using the specified API and configuration."""

    def __init__(self, config, api) -> None:
        self.config = config
        self.api = api

    def check_for_system_prompt(self) -> bool:
        """Checks if the prompt includes a system message at the start."""
        prompts = self.config.load_prompts()
        return prompts["conversation"][0]["role"] == "system"

    async def minimal_prompt(self, pair) -> str:
        """Sends a minimal prompt to the API."""
        prompts = self.config.load_prompts()
        system_prompt = self.check_for_system_prompt()
        conversation_length = len(prompts["conversation"])

        if (conversation_length == 3 and system_prompt) or (
            conversation_length == 2 and not system_prompt
        ):
            insert_idx = 1 if system_prompt else 0
            insert_regions(prompts, pair, insert_idx)
            request_prompts = prompts["conversation"][: conversation_length - 1]
            response = await self.api.send_request(
                request_prompts, logprobs=True, top_logprobs=2
            )
            return json.dumps(
                {
                    "connection": self.api.get_content(response),
                    "true_prob": self.api.get_true_prob(response),
                }
            )

        msg = "Prompt is not in the correct format"
        raise ValueError(msg)

    async def reasoning_prompt(self, pair) -> str:
        """Sends a reasoning prompt to the API."""
        prompts = self.config.load_prompts()
        system_prompt = self.check_for_system_prompt()
        conversation_length = len(prompts["conversation"])

        if (conversation_length == 5 and system_prompt) or (
            conversation_length == 4 and not system_prompt
        ):
            insert_idx = 1 if system_prompt else 0
            insert_regions(prompts, pair, insert_idx)
            response = await self.api.send_request(
                prompts["conversation"][: (conversation_length - 3)]
            )
            reasoning = self.api.get_content(response)

            update_message(prompts, insert_idx + 1, reasoning)
            response = await self.api.send_request(
                prompts["conversation"][: 3 + insert_idx], logprobs=True, top_logprobs=2
            )
            connection = self.api.get_content(response)
            true_prob = self.api.get_true_prob(response)

            return json.dumps(
                {
                    "connection": connection,
                    "reasoning": reasoning,
                    "true_prob": true_prob,
                }
            )
        msg = "Prompt is not in the correct format"
        raise ValueError(msg)

    async def chain_of_thought_prompt(self, pair) -> str:
        """Sends a chain of thought prompt to the API."""
        prompts = self.config.load_prompts()
        system_prompt = self.check_for_system_prompt()
        conversation_length = len(prompts["conversation"])

        if (conversation_length == 7 and system_prompt) or (
            conversation_length == 6 and not system_prompt
        ):
            insert_idx = 1 if system_prompt else 0
            insert_regions(prompts, pair, insert_idx)
            response = await self.api.send_request(
                prompts["conversation"][: (insert_idx + 1)], max_tokens=100
            )
            background = self.api.get_content(response)
            update_message(prompts, insert_idx + 1, background)

            response = await self.api.send_request(
                prompts["conversation"][: (3 + insert_idx)]
            )
            reasoning = self.api.get_content(response)
            update_message(prompts, 3 + insert_idx, reasoning)

            response = await self.api.send_request(
                prompts["conversation"][: (5 + insert_idx)],
                logprobs=True,
                top_logprobs=2,
            )
            connection = self.api.get_content(response)
            true_prob = self.api.get_true_prob(response)

            update_message(prompts, 5 + insert_idx, connection)
            return json.dumps(
                {
                    "connection": connection,
                    "reasoning": reasoning,
                    "background": background,
                    "true_prob": true_prob,
                }
            )
        msg = "Prompt is not in the correct format"
        raise ValueError(msg)

    async def run_prompt(self, pair, **optional_args) -> str:
        """Runs the specified prompt type for the given region pair."""
        prompt_func = getattr(self, self.config.prompt_type)
        return await prompt_func(pair, **optional_args)
