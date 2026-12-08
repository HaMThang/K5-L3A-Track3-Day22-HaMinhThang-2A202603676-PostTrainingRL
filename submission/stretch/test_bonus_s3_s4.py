"""Unit tests for Bonus S3 (JSON verifier) and S4 (Dr. GRPO objective)."""

import pytest

from submission.stretch.json_verifier import verify_json_answer
from submission.stretch.objectives_s4 import dr_grpo_advantages, dr_grpo_loss


@pytest.mark.parametrize(
    "text,answer,truncated,expected",
    [
        ('{"answer": 12}', "12", False, 1.0),
        ('  {"answer": -7}\n', "-7", False, 1.0),
        ('{"answer": 0}', "0", False, 1.0),
        # Duplicate keys rejected
        ('{"answer": 12, "answer": 12}', "12", False, 0.0),
        ('{"answer": 99, "answer": 12}', "12", False, 0.0),
        # Bool rejected (even though isinstance(True, int) is True in Python)
        ('{"answer": true}', "1", False, 0.0),
        ('{"answer": false}', "0", False, 0.0),
        # Wrong type / schema / value / truncated
        ('{"answer": "12"}', "12", False, 0.0),
        ('{"answer": 12.0}', "12", False, 0.0),
        ('{"answer": 12, "extra": 1}', "12", False, 0.0),
        ('{"result": 12}', "12", False, 0.0),
        ('{"answer": 13}', "12", False, 0.0),
        ('{"answer": 12}', "12", True, 0.0),
        ("not json", "12", False, 0.0),
    ],
)
def test_s3_json_verifier(text, answer, truncated, expected):
    assert verify_json_answer(text, answer, truncated) == expected


def test_s4_dr_grpo_hand_calculated_example():
    adv = dr_grpo_advantages([1.0, 0.0])
    assert adv == pytest.approx([0.5, -0.5])

    loss = dr_grpo_loss(
        ratios=[[1.0, 1.0], [1.0, 1.0, 1.0, 1.0]],
        advantages=adv,
        masks=[[1, 1], [1, 1, 1, 1]],
        max_completion_length=4,
    )
    assert loss == pytest.approx(0.125)
