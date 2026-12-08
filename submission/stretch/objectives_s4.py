"""Bonus S4: Dr. GRPO objective variant (unscaled group advantage + fixed-budget loss)."""


def dr_grpo_advantages(rewards: list[float]) -> list[float]:
    """Compute unscaled group advantages `r_i - mean(r)` (Dr. GRPO).

    Hand-calculated example:
      rewards = [1.0, 0.0] -> mean = 0.5 -> advantages = [0.5, -0.5].
      (Avoids amplifying low-variance groups by 1 / std.)
    """
    if not isinstance(rewards, list) or not rewards:
        raise ValueError("rewards phải là list khác rỗng")
    mean_reward = sum(rewards) / len(rewards)
    return [float(r - mean_reward) for r in rewards]


def dr_grpo_loss(
    ratios: list[list[float]],
    advantages: list[float],
    masks: list[list[int]],
    max_completion_length: int,
    epsilon: float = 0.2,
    epsilon_high: float = 0.28,
) -> float:
    """Aggregate clipped token loss normalized by `len(ratios) * max_completion_length`.

    Hand-calculated example:
      ratios = [[1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]
      masks  = [[1, 1], [1, 1, 1, 1]]
      advantages = [0.5, -0.5], max_completion_length = 4
      token losses: seq0 -> -0.5 * 2 = -1.0; seq1 -> +0.5 * 4 = +2.0; sum = 1.0
      normalized by (2 * 4) = 8 -> 1.0 / 8 = 0.125.
    """
    if max_completion_length <= 0:
        raise ValueError("max_completion_length phải dương")
    if not (len(ratios) == len(advantages) == len(masks)) or not ratios:
        raise ValueError("ratios, advantages và masks phải cùng độ dài dương")

    total_loss = 0.0
    for seq_ratios, adv, seq_mask in zip(ratios, advantages, masks, strict=True):
        if len(seq_ratios) != len(seq_mask):
            raise ValueError("Độ dài ratio và mask không khớp")
        for ratio, active in zip(seq_ratios, seq_mask, strict=True):
            if not active:
                continue
            clipped = min(max(ratio, 1.0 - epsilon), 1.0 + epsilon_high)
            total_loss += -min(ratio * adv, clipped * adv)

    return total_loss / (len(ratios) * max_completion_length)
