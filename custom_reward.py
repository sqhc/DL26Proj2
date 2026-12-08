"""Shared fixed prompt template, answer parser, and GRPO reward functions.

Strictly uses only the provided training labels during training (RLVR).
No calculators, symbolic solvers, or external tools are used at inference time.
"""
import re

INVALID = -999999


def parse_answer(text: str) -> int:
    """Exact parser matching starterkit/reward.py.

    Requires exactly one line starting with FINAL: and that it be the final
    non-empty line containing an integer (up to 6 digits).
    """
    if not text or not text.strip():
        return INVALID
    if len(re.findall(r"(?im)^\s*FINAL\s*:", text)) != 1:
        return INVALID
    last_line = text.strip().splitlines()[-1].strip()
    match = re.fullmatch(r"FINAL:\s*([+-]?[0-9]{1,6})", last_line, re.I)
    if not match:
        return INVALID
    return int(match.group(1))


def messages(expression: str, prompt_style: str = "structured"):
    """Fixed prompt template (never conditioned on row ID or difficulty)."""
    if prompt_style == "starter":
        return [
            {
                "role": "user",
                "content": (
                    f"Calculate {expression}. Use standard order of operations. "
                    "Show brief working if helpful. End with a separate line FINAL: "
                    "followed by the integer answer. For example: FINAL: 42"
                ),
            }
        ]
    # Improved fixed prompt encouraging concise step-by-step arithmetic decomposition
    return [
        {
            "role": "system",
            "content": (
                "You are a precise arithmetic solver. Follow standard order of operations "
                "(parentheses, then multiplication, then addition/subtraction). "
                "Show concise step-by-step working (for 2-digit multiplication, split into tens and ones).\n"
                "Example 1: 23 * 14 - 5 -> 23*10=230, 23*4=92, 230+92=322, 322-5=317\nFINAL: 317\n"
                "Example 2: (14 - 27) * 16 -> 14-27=-13, -13*10=-130, -13*6=-78, -130-78=-208\nFINAL: -208\n"
                "End your response with a single final line: FINAL: <integer>"
            ),
        },
        {
            "role": "user",
            "content": f"Calculate: {expression}",
        },
    ]


def _extract_texts(completions):
    return [c[0]["content"] if isinstance(c, list) else str(c) for c in completions]


def starter_reward(completions, answer, **kwargs):
    """Exact starter reward: 1.0 correct, 0.1 valid format, 0.0 invalid."""
    texts = _extract_texts(completions)
    rewards = []
    for t, a in zip(texts, answer):
        pred = parse_answer(t)
        if pred == int(a):
            rewards.append(1.0)
        elif pred != INVALID:
            rewards.append(0.1)
        else:
            rewards.append(0.0)
    return rewards


def shaped_reward(completions, answer, **kwargs):
    """Shaped RLVR reward designed to reduce zero-variance GRPO groups.

    - Exact match: 1.0 (plus small conciseness bonus up to +0.05 if clean & concise)
    - Valid format but wrong answer:
        base format credit (0.10) + smooth closeness credit up to +0.25 based on
        relative error |pred - target| / max(|target|, 10), giving gradient signal
        when all G completions miss the exact integer on hard questions.
    - Invalid format: 0.0 (or 0.03 if FINAL: appears at all, to bootstrap formatting).
    """
    texts = _extract_texts(completions)
    rewards = []
    for t, a in zip(texts, answer):
        target = int(a)
        pred = parse_answer(t)
        if pred == target:
            # Slight preference for concise, non-rambling traces
            len_bonus = 0.05 if len(t) <= 220 else 0.0
            rewards.append(1.0 + len_bonus)
        elif pred != INVALID:
            rel_err = abs(pred - target) / max(abs(target), 10)
            closeness = max(0.0, 1.0 - rel_err)
            rewards.append(0.10 + 0.25 * closeness)
        else:
            # Tiny signal if model at least attempted FINAL:
            has_marker = bool(re.search(r"(?im)^\s*FINAL\s*:", t))
            rewards.append(0.03 if has_marker else 0.0)
    return rewards


if __name__ == "__main__":
    assert parse_answer("Working: 5 + 2 = 7\nFINAL: 7") == 7
    assert parse_answer("FINAL: -12") == -12
    for bad in ("7", "FINAL: 7\nFINAL: 8", "FINAL: 7.0", "FINAL: 7\nextra", ""):
        assert parse_answer(bad) == INVALID
    assert starter_reward(["FINAL: 7", "FINAL: 8", "7"], [7, 7, 7]) == [1.0, 0.1, 0.0]
    sr = shaped_reward(["FINAL: 100", "FINAL: 95", "FINAL: 500", "wrong"], [100, 100, 100, 100])
    assert sr[0] > sr[1] > sr[2] > sr[3]
    print("All custom_reward.py unit tests passed:", [round(x, 3) for x in sr])
