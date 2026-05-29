
"""Helpers for keeping inter-agent prompt context bounded."""
import os
import re
import textwrap


DEFAULT_AGENT_OUTPUT_MAX_CHARS = int(os.getenv("AGENT_OUTPUT_MAX_CHARS", "0"))
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_ANSWER_LINE_RE = re.compile(r"(?im)^\s*(?:the answer is|answer)[:\s]+(.+?)\s*$")
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)


def _collect_answer_signals(text: str) -> str:
    signals = []
    boxed = _BOXED_RE.findall(text)
    if boxed:
        signals.append(f"Final boxed answer seen: \\boxed{{{boxed[-1].strip()}}}")

    answer_lines = _ANSWER_LINE_RE.findall(text)
    if answer_lines:
        signals.append(f"Answer line seen: {answer_lines[-1].strip()}")

    code_blocks = _CODE_BLOCK_RE.findall(text)
    if code_blocks:
        code = textwrap.dedent(code_blocks[-1]).strip()
        if len(code) > 500:
            code = code[:240].rstrip() + "\n# ... omitted ...\n" + code[-240:].lstrip()
        signals.append("Last Python block:\n```python\n" + code + "\n```")

    return "\n".join(signals)


def compact_agent_output(text: str, max_chars: int | None = None) -> str:
    """Return a bounded peer-output summary for prompts.

    This keeps each agent free to think/generate, but prevents long or repetitive
    outputs from being copied wholesale into downstream agents' contexts.
    """
    if not isinstance(text, str):
        return ""
    if max_chars is None:
        max_chars = DEFAULT_AGENT_OUTPUT_MAX_CHARS
    if max_chars <= 0:
        return text
    if len(text) <= max_chars:
        return text

    signals = _collect_answer_signals(text)
    budget = max_chars - len(signals) - 120 if signals else max_chars - 80
    budget = max(400, budget)
    head_len = budget // 2
    tail_len = budget - head_len
    compacted = (
        text[:head_len].rstrip()
        + f"\n\n[... omitted {len(text) - budget} chars from this agent output ...]\n\n"
        + text[-tail_len:].lstrip()
    )
    if signals:
        return signals + "\n\n" + compacted
    return compacted
