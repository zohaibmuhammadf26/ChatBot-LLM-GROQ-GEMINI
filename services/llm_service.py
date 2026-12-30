import json
import time
from collections.abc import Iterator

from providers.base import BaseLLMProvider
from providers.gemini_provider import GeminiProvider
from providers.groq_provider import GroqProvider
from services.errors import LLMServerError, convert_error

# How many times to try when the provider has a server error (500-599)
MAX_ATTEMPTS = 3

# The values are the classes themselves (no brackets), not objects yet
# To support a new provider, write its class and add it here
PROVIDERS: dict[str, type[BaseLLMProvider]] = {
    "groq": GroqProvider,
    "gemini": GeminiProvider,
}


def create_provider(name: str) -> BaseLLMProvider:
    """Create the provider with the given name."""

    # Look up the class by name; " Groq " and "groq" both work.
    # .get() returns None if the name is not in the dictionary.
    provider_class = PROVIDERS.get(name.strip().lower())
    if provider_class is None:
        raise ValueError(
            f"Unknown provider '{name}'. Choose from: {', '.join(PROVIDERS)}"
        )
    # The brackets () create the object, e.g. GroqProvider()
    return provider_class()


class LLMService:
    """Generates answers using whichever provider it is given."""

    # The provider is passed in from outside (called "dependency injection"),
    # so this class works with any provider
    def __init__(self, provider: BaseLLMProvider) -> None:
        self.provider = provider

    def generate(
        self, messages: list[dict[str, str]], json_mode: bool = False
    ) -> str:
        attempt = 1
        while True:
            try:
                # POLYMORPHISM: this one line runs Groq's or Gemini's
                # generate(), depending on which provider was passed in
                return self.provider.generate(messages, json_mode=json_mode)
            except Exception as error:
                self._wait_or_raise(error, attempt)
                attempt += 1

    def generate_json(self, messages: list[dict[str, str]]) -> dict:
        """Ask for a JSON answer and return it as a Python dictionary."""

        # The AI's answer is still text, just written in JSON format
        text = self.generate(messages, json_mode=True)

        # json.loads() turns that text into a dictionary.
        # It raises a ValueError if the text is not valid JSON.
        result = json.loads(text)
        if not isinstance(result, dict):
            raise ValueError("Expected a JSON object from the LLM")
        return result

    def stream(self, messages: list[dict[str, str]]) -> Iterator[str]:
        # Same idea as generate(), but gives the answer piece by piece
        attempt = 1
        while True:
            started = False
            try:
                for piece in self.provider.stream(messages):
                    started = True
                    yield piece
                return
            except Exception as error:
                # If part of the answer was already shown, do not retry:
                # the user would see the beginning twice
                if started:
                    raise convert_error(error) from error
                self._wait_or_raise(error, attempt)
                attempt += 1

    def _wait_or_raise(self, error: Exception, attempt: int) -> None:
        """Wait before the next try, or raise if trying again won't help."""

        llm_error = convert_error(error)

        # Only server errors are worth retrying. A 429 is not: more requests
        # would fail too, and could use up even more of the quota.
        if not isinstance(llm_error, LLMServerError) or attempt >= MAX_ATTEMPTS:
            # "from error" keeps the original error for debugging
            raise llm_error from error

        # Wait longer each time: 1 second, then 2 ("exponential backoff")
        time.sleep(2 ** (attempt - 1))
