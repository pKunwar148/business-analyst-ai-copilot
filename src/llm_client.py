"""Shared LLM access for every agent that needs a model.

Previously only the recommendation agent talked to an LLM, so provider logic
lived there. Now the supervisor and critic need it too, so it lives here.

Providers are tried in order and the system degrades to deterministic
behaviour if none are available. The app must always run without a key.
"""

import json
import os
import re


def _gemini_available():
    return bool(os.getenv("GOOGLE_API_KEY"))


def _github_available():
    return bool(os.getenv("GITHUB_TOKEN"))


def _call_gemini(system_prompt, user_prompt, temperature):
    from langchain_google_genai import ChatGoogleGenerativeAI

    llm = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        temperature=temperature,
    )

    return llm.invoke([("system", system_prompt), ("human", user_prompt)]).content


def _call_github_models(system_prompt, user_prompt, temperature):
    """GitHub Models serves OpenAI models over an OpenAI-compatible API."""
    from openai import OpenAI

    client = OpenAI(
        base_url="https://models.github.ai/inference",
        api_key=os.environ["GITHUB_TOKEN"],
    )

    response = client.chat.completions.create(
        model=os.getenv("GITHUB_MODEL", "openai/gpt-4.1-mini"),
        temperature=temperature,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    return response.choices[0].message.content


PROVIDERS = {
    "gemini": {
        "label": "Gemini",
        "available": _gemini_available,
        "call": _call_gemini,
        "key_name": "GOOGLE_API_KEY",
    },
    "github": {
        "label": "GitHub Models (OpenAI)",
        "available": _github_available,
        "call": _call_github_models,
        "key_name": "GITHUB_TOKEN",
    },
}

PROVIDER_ORDER = ["gemini", "github"]

# Tests and offline runs inject a callable here to avoid real network calls.
_TEST_HOOK = None


def set_test_hook(fn):
    """Install a stub used instead of any real provider. Pass None to clear."""
    global _TEST_HOOK
    _TEST_HOOK = fn


def any_provider_available():
    return _TEST_HOOK is not None or any(p["available"]() for p in PROVIDERS.values())


def call_llm(system_prompt, user_prompt, temperature=0.2, provider="auto"):
    """Returns (text, provider_label, errors). text is None if all failed."""
    if _TEST_HOOK is not None:
        return _TEST_HOOK(system_prompt, user_prompt), "stub", []

    chain = [provider] if provider in PROVIDERS else PROVIDER_ORDER
    errors = []

    for name in chain:
        config = PROVIDERS[name]

        if not config["available"]():
            errors.append(f"{config['label']}: {config['key_name']} not set")
            continue

        try:
            output = config["call"](system_prompt, user_prompt, temperature)

            if output and output.strip():
                return output, config["label"], errors

            errors.append(f"{config['label']}: empty response")
        except Exception as exc:
            errors.append(f"{config['label']}: {type(exc).__name__}: {exc}")

    return None, None, errors


def call_llm_json(system_prompt, user_prompt, temperature=0.0, provider="auto"):
    """Call the LLM and parse a JSON object out of the reply.

    Models wrap JSON in prose or code fences often enough that parsing has to
    be defensive. Returns (parsed_dict_or_None, provider_label, errors).
    """
    text, label, errors = call_llm(system_prompt, user_prompt, temperature, provider)

    if not text:
        return None, label, errors

    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()

    try:
        return json.loads(cleaned), label, errors
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)

    if match:
        try:
            return json.loads(match.group(0)), label, errors
        except json.JSONDecodeError as exc:
            errors.append(f"JSON parse failed: {exc}")
    else:
        errors.append("No JSON object found in model reply")

    return None, label, errors
