# LLMs do not remember earlier messages by themselves.
# We save every message here and send the full list with each question.
class ConversationMemory:
    """Stores the messages of one conversation."""

    def __init__(self, system_prompt: str = "") -> None:
        # Each item is {"role": ..., "content": ...}
        self.messages: list[dict[str, str]] = []

        # The system prompt goes first, so the AI reads it before the chat
        if system_prompt:
            self.messages.append({"role": "system", "content": system_prompt})

    # Save what the user typed
    def add_user(self, content: str) -> None:
        self.messages.append({"role": "user", "content": content})

    # Save what the AI answered ("assistant" is the standard name for the AI)
    def add_assistant(self, content: str) -> None:
        self.messages.append({"role": "assistant", "content": content})

    # Remove the newest message, used when a request fails
    def remove_last(self) -> None:
        self.messages.pop()
