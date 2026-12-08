"""LLM providers for the analysis agent. Each provider runs the same tool loop over the same Toolbox.

  anthropic  Claude via the official Anthropic SDK (default model claude-opus-5-5, adaptive thinking,
             server-side refusal fallback enabled).
  groq       Groq's OpenAI-compatible chat completions API (default model openai/gpt-oss-120b).
  offline    No LLM: a deterministic analyst that picks tools by keyword and writes a templated summary.
             Used automatically when no API key is configured, so the app is fully demonstrable offline.

API keys are read from the server environment only and never sent to the browser.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from ..config import get_settings
from .guardrails import SYSTEM_PROMPT
from .tools import Toolbox

log = logging.getLogger("metriclens.llm")

DEFAULT_MODELS = {"anthropic": "claude-opus-5-5", "groq": "openai/gpt-oss-120b", "offline": "rule-based analyst"}


class LLMError(RuntimeError):
    pass


@dataclass
class ProviderInfo:
    name: str
    model: str
    note: str | None = None

    def public(self) -> dict:
        return {"provider": self.name, "model": self.model, "note": self.note}


def resolve_provider() -> ProviderInfo:
    s = get_settings()
    wanted = s.llm_provider
    keys = {"anthropic": s.anthropic_api_key, "groq": s.groq_api_key}
    if wanted == "offline":
        return ProviderInfo("offline", DEFAULT_MODELS["offline"])
    if wanted in keys:
        # Anthropic without a key: the SDK finds credentials itself (e.g. from `ant auth login`);
        # if it cannot, the call raises and the agent falls back to the offline analyst.
        if keys[wanted] or wanted == "anthropic":
            return ProviderInfo(wanted, s.llm_model or DEFAULT_MODELS[wanted])
        return ProviderInfo("offline", DEFAULT_MODELS["offline"],
                            note=f"LLM_PROVIDER={wanted} but no API key is set; using the offline analyst.")
    for name in ("anthropic", "groq"):
        if keys[name]:
            return ProviderInfo(name, s.llm_model or DEFAULT_MODELS[name])
    return ProviderInfo("offline", DEFAULT_MODELS["offline"], note="No LLM API key configured; using the offline analyst.")


def run_llm(info: ProviderInfo, toolbox: Toolbox, history: list[dict], user_message: str, mode: str) -> str:
    if info.name == "anthropic":
        return _run_anthropic(info, toolbox, history, user_message)
    if info.name == "groq":
        return _run_groq(info, toolbox, history, user_message)
    from .offline import run_offline

    return run_offline(toolbox, user_message, mode)


# ------------------------------------------------------------------------------------------ Anthropic
def _run_anthropic(info: ProviderInfo, toolbox: Toolbox, history: list[dict], user_message: str) -> str:
    import anthropic

    s = get_settings()
    try:
        client = (anthropic.Anthropic(api_key=s.anthropic_api_key, timeout=180.0) if s.anthropic_api_key
                  else anthropic.Anthropic(timeout=180.0))
    except Exception as exc:  # no key and no signed-in profile
        raise LLMError("No Anthropic credentials found (set ANTHROPIC_API_KEY or run `ant auth login`).") from exc
    tools = [{"name": t["name"], "description": t["description"], "input_schema": t["input_schema"]} for t in toolbox.specs]
    messages: list = [*history, {"role": "user", "content": user_message}]
    for step in range(s.agent_max_steps + 1):
        final_step = step == s.agent_max_steps
        try:
            resp = client.beta.messages.create(
                model=info.model,
                max_tokens=16000,
                system=SYSTEM_PROMPT,
                tools=tools,
                tool_choice={"type": "none"} if final_step else {"type": "auto"},
                messages=messages,
                output_config={"effort": s.llm_effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.AuthenticationError as exc:
            raise LLMError("The Anthropic API key was rejected.") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError("Anthropic rate limit reached; try again shortly.") from exc
        except anthropic.BadRequestError as exc:
            raise LLMError(f"Anthropic rejected the request: {exc.message}") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Anthropic API error ({exc.status_code}).") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("Could not reach the Anthropic API.") from exc

        if resp.stop_reason == "refusal":
            return "The model declined to answer this request."
        # Pass the full content back unchanged (thinking blocks must be preserved across tool turns).
        messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason == "tool_use":
            results = []
            for block in resp.content:
                if block.type == "tool_use":
                    out = toolbox.run(block.name, block.input)
                    results.append({"type": "tool_result", "tool_use_id": block.id,
                                    "content": json.dumps(out, ensure_ascii=False), "is_error": "error" in out})
            messages.append({"role": "user", "content": results})
            continue
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        if resp.stop_reason == "max_tokens":
            text += "\n\n_(Response truncated at the token limit.)_"
        return text or "The model returned no text."
    return "The analysis did not finish within the tool-call limit."


# ------------------------------------------------------------------------------------------ Groq
def _run_groq(info: ProviderInfo, toolbox: Toolbox, history: list[dict], user_message: str) -> str:
    import openai

    s = get_settings()
    client = openai.OpenAI(api_key=s.groq_api_key, base_url="https://api.groq.com/openai/v1", timeout=120.0)
    tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                               "parameters": t["input_schema"]}} for t in toolbox.specs]
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}, *history, {"role": "user", "content": user_message}]
    for step in range(s.agent_max_steps + 1):
        final_step = step == s.agent_max_steps
        try:
            resp = client.chat.completions.create(
                model=info.model, messages=messages, tools=tools,
                tool_choice="none" if final_step else "auto", temperature=0.2, max_tokens=4096,
            )
        except openai.AuthenticationError as exc:
            raise LLMError("The Groq API key was rejected.") from exc
        except openai.RateLimitError as exc:
            raise LLMError("Groq rate limit reached; try again shortly.") from exc
        except openai.APIStatusError as exc:
            raise LLMError(f"Groq API error ({exc.status_code}): {str(exc)[:200]}") from exc
        except openai.APIConnectionError as exc:
            raise LLMError("Could not reach the Groq API.") from exc
        msg = resp.choices[0].message
        if msg.tool_calls:
            messages.append({"role": "assistant", "content": msg.content or "",
                             "tool_calls": [tc.model_dump() for tc in msg.tool_calls]})
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = None
                out = toolbox.run(tc.function.name, args) if isinstance(args, dict) else {"error": "Arguments were not valid JSON."}
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(out, ensure_ascii=False)})
            continue
        return (msg.content or "").strip() or "The model returned no text."
    return "The analysis did not finish within the tool-call limit."
