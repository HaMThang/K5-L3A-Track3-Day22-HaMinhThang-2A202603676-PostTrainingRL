"""Scalar exercises for grouped policy objectives."""

import math


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if not isinstance(rewards, list):
        raise ValueError("rewards phải là list")
    if not isinstance(G, int) or isinstance(G, bool) or G < 1:
        raise ValueError("G phải là int dương")
    if scale not in ("group", "batch", "none"):
        raise ValueError("scale không hợp lệ")
    if (not isinstance(eps, (int, float)) or isinstance(eps, bool)
            or not math.isfinite(eps) or eps < 0):
        raise ValueError("eps phải là số hữu hạn không âm")

    if not rewards:
        return [], 0.0
    if len(rewards) % G != 0:
        raise ValueError("Độ dài rewards phải là bội của G")

    for reward in rewards:
        if (not isinstance(reward, (int, float)) or isinstance(reward, bool)
                or not math.isfinite(reward)):
            raise ValueError("Mỗi reward phải là số hữu hạn")

    def sample_std(values: list[float]) -> float:
        if len(values) < 2:
            return 0.0
        mean = math.fsum(values) / len(values)
        variance = math.fsum((value - mean) ** 2 for value in values) / (len(values) - 1)
        return math.sqrt(max(0.0, variance))

    batch_std = sample_std(rewards)
    advantages = []
    zero_std_count = 0

    for start in range(0, len(rewards), G):
        group = rewards[start:start + G]
        mean = math.fsum(group) / G
        group_std = sample_std(group)

        if scale == "batch":
            std_for_scale = batch_std
            denominator = batch_std + eps
        elif scale == "group":
            std_for_scale = group_std
            denominator = group_std + eps
        else:
            std_for_scale = group_std
            denominator = 1.0

        if std_for_scale <= 1e-8:
            zero_std_count += 1

        if denominator == 0:
            advantages.extend([0.0] * G)
        else:
            advantages.extend([(reward - mean) / denominator for reward in group])

    zero_std_fraction = zero_std_count / (len(rewards) // G)
    return advantages, zero_std_fraction


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    if (not isinstance(ratio, (int, float)) or isinstance(ratio, bool)
            or not math.isfinite(ratio) or ratio < 0):
        raise ValueError("ratio phải là số hữu hạn không âm")
    if (not isinstance(adv, (int, float)) or isinstance(adv, bool)
            or not math.isfinite(adv)):
        raise ValueError("adv phải là số hữu hạn")
    if (not isinstance(eps_low, (int, float)) or isinstance(eps_low, bool)
            or not math.isfinite(eps_low) or eps_low < 0):
        raise ValueError("eps_low phải là số hữu hạn không âm")

    if eps_high is None:
        eps_high = eps_low
    if (not isinstance(eps_high, (int, float)) or isinstance(eps_high, bool)
            or not math.isfinite(eps_high) or eps_high < 0):
        raise ValueError("eps_high phải là số hữu hạn không âm")

    lower = 1.0 - eps_low
    upper = 1.0 + eps_high
    clipped_ratio = min(max(ratio, lower), upper)
    surrogate = ratio * adv
    clipped_surrogate = clipped_ratio * adv
    return -min(surrogate, clipped_surrogate)


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    if not isinstance(per_token, list) or not isinstance(mask, list):
        raise ValueError("per_token và mask phải là list")
    if len(per_token) != len(mask):
        raise ValueError("per_token và mask phải trùng kích thước")
    if loss_type not in ("grpo", "dapo"):
        raise ValueError("loss_type phải là grpo hoặc dapo")

    kept_by_completion = []
    all_kept = []

    for losses, completion_mask in zip(per_token, mask):
        if not isinstance(losses, list) or not isinstance(completion_mask, list):
            raise ValueError("Mỗi hàng loss và mask phải là list")
        if len(losses) != len(completion_mask):
            raise ValueError("Loss và mask phải trùng kích thước theo từng hàng")

        kept = []
        for loss, mask_value in zip(losses, completion_mask):
            if (not isinstance(loss, (int, float)) or isinstance(loss, bool)
                    or not math.isfinite(loss)):
                raise ValueError("Token loss phải là số hữu hạn")
            if (not isinstance(mask_value, int) or isinstance(mask_value, bool)
                    or mask_value not in (0, 1)):
                raise ValueError("Mask chỉ được 0 hoặc 1")
            if mask_value == 1:
                kept.append(loss)
                all_kept.append(loss)
        kept_by_completion.append(kept)

    if not per_token:
        return 0.0

    if loss_type == "dapo":
        if not all_kept:
            return 0.0
        return math.fsum(all_kept) / len(all_kept)

    completion_means = []
    for kept in kept_by_completion:
        completion_means.append(math.fsum(kept) / len(kept) if kept else 0.0)
    return math.fsum(completion_means) / len(completion_means)
