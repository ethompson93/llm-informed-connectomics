"""
API methods making asynchronous API calls
with different LLM providers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import anthropic
import groq
import numpy as np
from anthropic import AsyncAnthropic
from groq import AsyncGroq
from openai import AsyncOpenAI
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)


class APIAsync(ABC):
    """Abstract base class for asynchronous API interactions."""

    client: Any

    def __init__(self, config) -> None:
        self.client = self.create_client()
        self.model = config.model
        self.temperature = config.temperature
        self.prompts = config.prompts

    @abstractmethod
    def create_client(self) -> object:
        """Method to create a client, must be implemented by subclasses"""

    def get_completion_params(
        self,
        messages: list[dict[str, str]],
        max_tokens=500,
        stop=None,
        seed=123,
        logprobs=None,
        top_logprobs=None,
        tools=None,
        websearch=None,
    ) -> dict:
        """Prepares parameters for the completion request."""
        # Validate inputs
        if not isinstance(messages, list) or not all(
            isinstance(msg, dict) for msg in messages
        ):
            msg = "Messages must be a list of dictionaries."
            raise ValueError(msg)

        # Ensure websearch is safely handled
        websearch = websearch or []  # Default to empty list if None

        params = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": self.temperature,
            "stop": stop,
            "seed": seed,
            "logprobs": logprobs,
            "top_logprobs": top_logprobs,
        }

        # Add optional tools
        if tools:
            params["tools"] = tools

        return params

    @abstractmethod
    async def send_request(self, messages: list, **kwargs) -> object:
        """Method to send a request, must be implemented by subclasses"""
        ...

    @abstractmethod
    def get_content(self, completion) -> str:
        """Method to get the content from the completion"""
        ...


class GroqAPI(APIAsync):
    """Class to interact with the Groq API"""

    client: AsyncGroq

    def create_client(self) -> AsyncGroq:
        """Creates and returns an asynchronous Groq client."""
        return AsyncGroq()

    @retry(
        wait=wait_random_exponential(multiplier=2, min=4, max=60),
        stop=stop_after_attempt(10),
        retry=retry_if_exception_type(groq.RateLimitError),
        reraise=True,
    )
    async def send_request(self, messages: list[dict[str, str]], **kwargs) -> object:
        """Sends a request to the Groq API."""
        params = self.get_completion_params(messages, **kwargs)
        params.pop("logprobs", None)
        params.pop("top_logprobs", None)
        return await self.client.chat.completions.create(**params)

    def get_content(self, completion) -> str:
        """Extracts and returns the content from the Groq completion response."""
        return completion.choices[0].message.content

    def get_true_prob(self, completion) -> None:
        """Not implemented for Groq."""

    def get_citations(self, completion) -> None:
        """Method to get citations from the completion response"""


class OpenaiAPI(APIAsync):
    """Class to interact with the OpenAI API"""

    client: AsyncOpenAI

    def create_client(self) -> AsyncOpenAI:
        """Creates and returns an asynchronous OpenAI client."""
        return AsyncOpenAI()

    async def send_request(self, messages, **kwargs) -> object:
        """Sends a request to the OpenAI API."""
        params = self.get_completion_params(messages, **kwargs)
        # change max_tokens to max_completion_tokens for OpenAI
        if "max_tokens" in params:
            params["max_completion_tokens"] = params.pop("max_tokens")
        return await self.client.chat.completions.create(**params)

    def get_content(self, completion) -> str:
        """Extracts and returns the content from the OpenAI completion response."""
        return completion.choices[0].message.content

    def get_token_prob(self, completion, token: str) -> float:
        """Method to get the probability of a token in the completion response"""
        responses = completion.choices[0].logprobs.content[0].top_logprobs
        if responses == []:
            msg = "Need to set top_logprobs parameter"
            raise Exception(msg)

        token_prob = [
            np.exp(response.logprob)
            for response in responses
            if token in response.token
        ]

        return token_prob[0] if token_prob else 0.0

    def get_all_token_probs(self, completion) -> dict:
        """Method to get the probability of all tokens in the completion response"""
        responses = completion.choices[0].logprobs.content[0].top_logprobs
        if responses == []:
            msg = "Need to set top_logprobs parameter"
            raise Exception(msg)

        return {response.token: np.exp(response.logprob) for response in responses}

    def get_true_prob(self, completion) -> float:
        """Method to get the probability of the "true" token in completion response"""
        true_prob = self.get_token_prob(completion, "true") + self.get_token_prob(
            completion, "True"
        )

        if true_prob == 0:
            false_prob = self.get_token_prob(completion, "false") + self.get_token_prob(
                completion, "False"
            )
            true_prob = 1 - false_prob

        return true_prob

    def get_citations(self, completion) -> None:
        """Not implemented for OpenAI"""


class AnthropicAPI(APIAsync):
    """Class to interact with the Anthropic API"""

    client: AsyncAnthropic
    max_tokens = 4000

    def create_client(self) -> AsyncAnthropic:
        """Creates and returns an asynchronous Anthropic client."""
        return AsyncAnthropic()

    @retry(
        wait=wait_random_exponential(multiplier=2, min=4, max=60),
        stop=stop_after_attempt(10),
        retry=retry_if_exception_type(anthropic.RateLimitError),
        reraise=True,
    )
    async def send_request(self, messages, **kwargs) -> object:
        """Sends a request to the Anthropic API."""
        params = self.get_completion_params(messages, **kwargs)
        del params["logprobs"]
        del params["top_logprobs"]
        del params["stop"]
        del params["seed"]
        # API version 2026-10-21 (anthropic SDK >= 2.0) rejects sampling
        # parameters, so Claude models always use their default sampling.
        del params["temperature"]
        # Newer Claude models always think, and thinking counts towards
        # max_tokens, so allow room for it on top of the answer.
        params["max_tokens"] = self.max_tokens
        # check for system prompt
        if messages[0]["role"] == "system":
            params["system"] = messages.pop(0)["content"]

        return await self.client.messages.create(**params)

    def get_content(self, completion) -> str:
        """Extracts and returns the content from the Anthropic completion response."""
        # Newer Claude models always think, so the response can start with
        # thinking blocks; the answer is in the text blocks.
        text = "".join(
            block.text for block in completion.content if block.type == "text"
        )
        if not text:
            msg = (
                "Anthropic response has no text "
                f"(stop_reason={completion.stop_reason!r}); "
                "if it is 'max_tokens', thinking used up the token limit"
            )
            raise ValueError(msg)
        return text

    def get_true_prob(self, completion) -> None:
        """Not implemented for Anthropic."""

    def get_citations(self, completion) -> None:
        """Method to get citations from the completion response"""
