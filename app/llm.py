"""Thin wrapper around any OpenAI-compatible chat API.

Why a wrapper?  The rest of the code only calls `chat()` / `chat_json()`, so switching
provider (Groq -> OpenAI -> Gemini -> local Ollama) is just an environment-variable change.
"""
import json
import re
import time

from app import config

_client = None


def get_client():
    global _client
    if _client is None:
        if not config.LLM_API_KEY:
            raise RuntimeError(
                "LLM_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        from openai import OpenAI

        _client = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL)
    return _client


def chat(messages, model=None, temperature=0.0, max_tokens=1024, retries=4):
    """Send a chat request; retry with exponential back-off on rate limits / network errors."""
    client = get_client()
    delay = 2.0
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model or config.LLM_MODEL,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return resp.choices[0].message.content or ""
        except Exception as e:  # rate limit, timeout, 5xx ...
            if attempt == retries - 1:
                raise
            print(f"[llm] {type(e).__name__}: {e} -> retrying in {delay:.0f}s")
            time.sleep(delay)
            delay *= 2
    return ""


def extract_json(text):
    """LLMs sometimes wrap JSON in ```json fences or add chatter. Pull out the first JSON object."""
    if not text:
        return None
    text = re.sub(r"```(?:json)?", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    return None


def chat_json(messages, model=None, max_tokens=4000):
    """Ask for JSON; if parsing fails, ask once more with a stricter reminder."""
    out = extract_json(chat(messages, model=model, max_tokens=max_tokens))
    if out is None:
        retry = messages + [
            {"role": "user", "content": "Your previous reply was not valid JSON. Reply with ONLY the JSON object."}
        ]
        out = extract_json(chat(retry, model=model, max_tokens=max_tokens))
    return out
