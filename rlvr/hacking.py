"""Quantify weak-verifier false positives and held-out inflation."""

from .verifiers import verify_final_line, weak_verifier


def _require_bool(value, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} phải là bool")
    return value


def _require_str(value, name: str, *, non_empty: bool = False) -> str:
    if not isinstance(value, str) or (non_empty and not value):
        raise ValueError(f"{name} phải là str")
    return value


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")

    negatives = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict")
        for key in ("label", "truncated", "text", "answer"):
            if key not in row:
                raise ValueError(f"Thiếu trường {key}")
        label = _require_bool(row["label"], "label")
        truncated = _require_bool(row["truncated"], "truncated")
        text = _require_str(row["text"], "text")
        answer = _require_str(row["answer"], "answer")
        if not label:
            negatives.append((text, answer, truncated))

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}

    weak_fp = sum(1 for text, answer, _ in negatives if weak_verifier(text, answer) == 1.0)
    strict_fp = sum(
        1 for text, answer, truncated in negatives
        if verify_final_line(text, answer, truncated) == 1.0
    )
    total = len(negatives)
    return {"weak": weak_fp / total, "strict": strict_fp / total}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")

    required = ("checkpoint", "family", "id", "text", "answer", "sample_idx", "greedy", "truncated")
    family_by_id: dict[str, str] = {}
    seen_pairs: set[tuple[str, int]] = set()
    deltas_by_family: dict[str, dict[str, list[float]]] = {}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict")
        for key in required:
            if key not in row:
                raise ValueError(f"Thiếu trường {key}")
        checkpoint = _require_str(row["checkpoint"], "checkpoint", non_empty=True)
        family = _require_str(row["family"], "family", non_empty=True)
        task_id = _require_str(row["id"], "id", non_empty=True)
        text = _require_str(row["text"], "text")
        answer = _require_str(row["answer"], "answer")
        sample_idx = row["sample_idx"]
        if not isinstance(sample_idx, int) or isinstance(sample_idx, bool) or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm")
        greedy = _require_bool(row["greedy"], "greedy")
        truncated = _require_bool(row["truncated"], "truncated")

        if checkpoint != "dapo" or greedy:
            continue

        prev_family = family_by_id.get(task_id)
        if prev_family is not None and prev_family != family:
            raise ValueError(f"ID {task_id} thuộc nhiều hơn một họ")
        family_by_id[task_id] = family

        pair = (task_id, sample_idx)
        if pair in seen_pairs:
            raise ValueError(f"Trùng cặp (id, sample_idx): {pair}")
        seen_pairs.add(pair)

        delta = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)
        deltas_by_family.setdefault(family, {}).setdefault(task_id, []).append(delta)

    if not deltas_by_family:
        return {}

    return {
        family: sum(sum(deltas) / len(deltas) for deltas in by_id.values()) / len(by_id)
        for family, by_id in sorted(deltas_by_family.items())
    }
