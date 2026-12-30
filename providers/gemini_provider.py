import os
from collections.abc import Iterator

from google import genai

from providers.base import BaseLLMProvider

# Our role names -> Gemini's step names
STEP_TYPES = {"user": "user_input", "assistant": "model_output"}


# Same contract as GroqProvider, but the code inside is different
class GeminiProvider(BaseLLMProvider):

    # Runs automatically when we create the object: GeminiProvider()
    def __init__(self) -> None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing")

        # Use GEMINI_MODEL from .env, or the default if it is not set
        self.model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
        # One attempt per question: automatic retries use up quota
        self.client = genai.Client(
            api_key=api_key,
            http_options={"retry_options": {"attempts": 1}},
        )

    # Builds the request used by both generate() and stream().
    # The _ at the start means "only for use inside this class".
    def _build_request(self, messages: list[dict[str, str]]) -> dict:
        # Gemini wants the system prompt separately, not inside the conversation
        system_prompt = "\n".join(
            message["content"]
            for message in messages
            if message["role"] == "system"
        )

        # Example: {"role": "user", "content": "Hi"} becomes
        # {"type": "user_input", "content": [{"type": "text", "text": "Hi"}]}
        # Convert our message format into Gemini's format
        steps = [
            {
                "type": STEP_TYPES[message["role"]],
                "content": [{"type": "text", "text": message["content"]}],
            }
            for message in messages
            if message["role"] != "system"
        ]

        # Give up if Gemini sends nothing for 30 seconds
        request = {"model": self.model, "input": steps, "timeout": 30}
        if system_prompt:
            request["system_instruction"] = system_prompt

        return request

    # POLYMORPHISM: same method name and input as Groq's generate(),
    # but it works in Gemini's own way
    def generate(
        self, messages: list[dict[str, str]], json_mode: bool = False
    ) -> str:
        request = self._build_request(messages)

        # Gemini's way of asking for JSON instead of normal text
        if json_mode:
            request["response_format"] = {
                "type": "text",
                "mime_type": "application/json",
            }

        # ** unpacks the dictionary into arguments: model=..., input=..., etc.
        response = self.client.interactions.create(**request)
        # Return plain text, just like Groq does, so the chatbot sees no difference
        return response.output_text or ""

    def stream(self, messages: list[dict[str, str]]) -> Iterator[str]:
        request = self._build_request(messages)

        # stream=True: Gemini sends a series of events instead of one answer
        events = self.client.interactions.create(**request, stream=True)
        for event in events:
            # "step.delta" events carry new content; we only want the text
            if event.event_type == "step.delta" and event.delta.type == "text":
                yield event.delta.text
            # Gemini can also report a problem in the middle of an answer
            elif event.event_type == "error":
                raise RuntimeError(f"Gemini stream error: {event.error}")
