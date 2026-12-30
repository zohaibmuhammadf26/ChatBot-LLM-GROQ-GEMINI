import os

from dotenv import load_dotenv

from services.conversation_memory import ConversationMemory
from services.errors import LLMError
from services.llm_service import LLMService, create_provider

# Hidden instructions for the AI: its role, tone and rules.
# Change this text to change how the chatbot behaves.
SYSTEM_PROMPT = (
    "You are a friendly Python tutor. "
    "Explain things simply, for a beginner, in under 3 sentences. "
    "Include a short code example when it helps."
)


def chat(llm: LLMService) -> None:
    """Run the chat loop until the user types "exit"."""

    print('Chatbot started. Type "exit" to quit.')
    # Create the history for this conversation, starting with the system prompt
    memory = ConversationMemory(SYSTEM_PROMPT)

    # Repeat forever, until a "break" stops the loop
    while True:
        try:
            # Wait for the user to type; strip() removes extra spaces
            question = input("\nYOU: ").strip()
        # Ctrl+C or Ctrl+D also closes the chatbot cleanly
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        # Nothing typed: go back to the start of the loop and ask again
        if not question:
            continue

        # lower() makes "EXIT" and "Exit" work too
        if question.lower() == "exit":
            print("Goodbye!")
            break

        # Save the question first, so it is included in what we send
        memory.add_user(question)

        # end="" stays on the same line; flush=True shows the text immediately
        print("AI: ", end="", flush=True)
        answer = ""

        try:
            # Print each piece as soon as it arrives, and join them together.
            # The chatbot does not know which provider answers this.
            for piece in llm.stream(memory.messages):
                print(piece, end="", flush=True)
                answer += piece
            print()
        # Ctrl+C while the AI is answering stops the answer, not the chatbot
        except KeyboardInterrupt:
            print("\n[Answer stopped]")
        # 429 and 500 errors: these already have a clear message for the user
        except LLMError as error:
            print(f"\n{error}")
            answer = ""
        # Any other error: show it, but keep the chatbot running
        except Exception as error:
            print(f"\nLLM API error: {error}")
            answer = ""

        if answer:
            # Save the full answer so the AI remembers it next time
            memory.add_assistant(answer)
        else:
            # Drop the unanswered question so the history stays valid
            memory.remove_last()
            print("No answer received. Please try again.")


# This part only runs when you start this file directly: python main.py
if __name__ == "__main__":
    # 1. Load the API keys and settings from the .env file
    load_dotenv()
    # 2. Choose the provider ("groq" if LLM_PROVIDER is not set)
    provider = create_provider(os.getenv("LLM_PROVIDER", "groq"))
    # 3. Give the provider to the service, and start chatting
    chat(LLMService(provider))
