# ABC = Abstract Base Class: Python's tool for creating "contract" classes
from abc import ABC, abstractmethod
from collections.abc import Iterator


# ABSTRACTION: this class says WHAT a provider must do, not HOW.
# You cannot create a BaseLLMProvider directly, only classes built from it.
class BaseLLMProvider(ABC):
    """The contract every LLM provider must follow."""

    # Every child class MUST write its own generate().
    # If it doesn't, Python raises an error when you try to create it.
    @abstractmethod
    def generate(
        self, messages: list[dict[str, str]], json_mode: bool = False
    ) -> str:
        """
        Send the conversation to the LLM and return its answer.

        Each message looks like {"role": "user", "content": "Hi"},
        where role is "system", "user" or "assistant".
        "system" holds the developer's instructions for the AI.

        With json_mode=True the answer is JSON text. The messages must then
        contain the word "JSON" and describe the fields you want.
        """

    # Same input as generate(), but the answer arrives in small pieces.
    # Iterator[str] means: something you can loop over that gives strings.
    @abstractmethod
    def stream(self, messages: list[dict[str, str]]) -> Iterator[str]:
        """Send the conversation and yield the answer piece by piece."""
