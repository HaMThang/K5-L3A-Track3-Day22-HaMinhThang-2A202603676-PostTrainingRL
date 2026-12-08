"""Bonus S3: Strict JSON output verifier rejecting duplicate keys, bool, and wrong values."""

import json


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"Unsupported JSON constant: {value}")


def parse_json_answer(text: str) -> int | None:
    """Parse JSON object `{"answer": <int>}` without duplicate keys or bool."""
    if not isinstance(text, str):
        return None
    try:
        parsed = json.loads(
            text.strip(),
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except (ValueError, TypeError):
        return None

    if not isinstance(parsed, dict) or set(parsed.keys()) != {"answer"}:
        return None
    value = parsed["answer"]
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def verify_json_answer(text: str, answer: str, truncated: bool = False) -> float:
    """Verify strict JSON output against canonical integer `answer`."""
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    if not isinstance(truncated, bool) or truncated:
        return 0.0
    try:
        expected = int(answer)
    except ValueError:
        return 0.0
    if isinstance(expected, bool) or str(expected) != answer:
        return 0.0

    parsed = parse_json_answer(text)
    if parsed is None:
        return 0.0
    return 1.0 if parsed == expected else 0.0
