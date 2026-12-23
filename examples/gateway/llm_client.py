"""
An app calling a model through the gateway's LLM route, with the plain OpenAI client.
(Experimental — not production grade; the gateway will move to its own package.)

The app never holds the model provider's key: ``base_url`` is the gateway's /llm route and
``api_key`` is the user's own token, which the OpenAI client sends as ``Authorization: Bearer``.
The gateway decides on the user and the model, then calls the provider with its own key.
alice may use the model; bob is refused (HTTP 403, raised as ``PermissionDeniedError``).

Run gateway.py first. Config in .env / env: LLM_MODEL (an OpenRouter LiteLLM id, e.g.
openrouter/openai/gpt-5-mini; the gateway's upstream is OpenRouter, so the "openrouter/"
prefix is dropped), GATEWAY_URL.
"""
import os

import jwt
import openai
from dotenv import load_dotenv

load_dotenv()

GATEWAY = os.getenv("GATEWAY_URL", "http://127.0.0.1:9210")
MODEL = os.environ["LLM_MODEL"].removeprefix("openrouter/")


def demo_token(username: str) -> str:
    # Unsigned demo token: gateway.py runs with allow_unverified_tokens=True. A real app sends
    # the token its identity provider issued.
    return jwt.encode({"username": username}, "demo-secret", algorithm="HS256")  # nosemgrep: jwt-python-hardcoded-secret — demo identity for a runnable example; the gateway decodes without verifying


def ask(username: str, question: str, *, stream: bool = False) -> None:
    client = openai.OpenAI(base_url=f"{GATEWAY}/llm", api_key=demo_token(username))
    try:
        if stream:
            chunks = client.chat.completions.create(
                model=MODEL, messages=[{"role": "user", "content": question}], stream=True,
            )
            text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
        else:
            response = client.responses.create(model=MODEL, input=question)
            text = response.output_text
        print(f"[{username}] → {text.strip()}")
    except openai.PermissionDeniedError as exc:
        print(f"[{username}] → refused: {exc.body.get('message') if isinstance(exc.body, dict) else exc}")


if __name__ == "__main__":
    ask("alice", "In one sentence, what is attribute-based access control?")
    ask("alice", "Name three colours, comma-separated.", stream=True)
    ask("bob", "In one sentence, what is attribute-based access control?")
