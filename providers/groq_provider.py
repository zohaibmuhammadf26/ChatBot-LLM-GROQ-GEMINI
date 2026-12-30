import os
from collections.abc import Iterator

from groq import Groq

from providers.base import BaseLLMProvider


# INHERITANCE: GroqProvider is a type of BaseLLMProvider,
# so it must follow the contract and have a generate() method
class GroqProvider(BaseLLMProvider):

    # __init__ runs automatically when we create the object: GroqProvider()
    def __init__(self) -> None:
        # Read the secret key from the environment (loaded from .env in main.py)
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is missing")

        # "self." saves a value on the object so other methods can use it.
        # The second value is the default if GROQ_MODEL is not set.
        self.model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        # One attempt per question, giving up after 30 seconds
        self.client = Groq(api_key=api_key, timeout=30, max_retries=0)

    # This is Groq's own version of the generate() promised in base.py
    def generate(
        self, messages: list[dict[str, str]], json_mode: bool = False
    ) -> str:
        # Groq already understands our message format (including the "system"
        # role), so we send it as it is
        request = {"model": self.model, "messages": messages}

        # Force Groq to answer with a JSON object instead of normal text
        if json_mode:
            request["response_format"] = {"type": "json_object"}

        # ** unpacks the dictionary into arguments: model=..., messages=...
        response = self.client.chat.completions.create(**request)
        # The API can return several answers (choices); we take the first one.
        # If the content is None, return an empty string instead.
        return response.choices[0].message.content or ""

    def stream(self, messages: list[dict[str, str]]) -> Iterator[str]:
        # stream=True: Groq sends small chunks instead of one full answer
        chunks = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            stream=True,
        )
        for chunk in chunks:
            # Some chunks have no text (e.g. the last one), so we skip those
            if chunk.choices and chunk.choices[0].delta.content:
                # "yield" hands over one piece now, then continues the loop.
                # ("return" would end the method after the first piece.)
                yield chunk.choices[0].delta.content
