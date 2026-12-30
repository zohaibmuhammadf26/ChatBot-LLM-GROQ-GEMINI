# Our own error types, so the chatbot does not need to know
# about Groq's or Gemini's error classes.


class LLMError(Exception):
    """Base class: catching LLMError catches all the errors below."""


class LLMRateLimitError(LLMError):
    """429: too many requests, or the quota is used up."""


class LLMServerError(LLMError):
    """500-599: something went wrong on the provider's side."""


def convert_error(error: Exception) -> Exception:
    """Turn a provider's 429 or 5xx error into one of our own errors."""

    # Both Groq and Gemini store the HTTP code in error.status_code.
    # getattr() gives None if the error has no code (e.g. no internet).
    code = getattr(error, "status_code", None)

    if code == 429:
        return LLMRateLimitError(
            f"Rate limit reached (429). {_get_details(error)}"
        )
    if code is not None and 500 <= code < 600:
        return LLMServerError(
            f"The AI provider has a problem ({code}). Please try again later."
        )

    # Any other error (e.g. a wrong API key) stays as it is
    return error


def _get_details(error: Exception) -> str:
    """Find the provider's own message, which often says how long to wait."""

    # The body usually looks like {"error": {"message": "..."}}
    body = getattr(error, "body", None)
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        message = body["error"].get("message")
        if message:
            return message
    return "Please wait a while and try again."
