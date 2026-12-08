"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if (not isinstance(n, int) or isinstance(n, bool)
            or not isinstance(c, int) or isinstance(c, bool)
            or not isinstance(k, int) or isinstance(k, bool)):
        raise ValueError("n, c và k phải là int")
    if not 1 <= k <= n:
        raise ValueError("k phải thỏa 1 <= k <= n")
    if not 0 <= c <= n:
        raise ValueError("c phải thỏa 0 <= c <= n")

    failures = n - c
    if failures < k:
        return 1.0
    return 1.0 - (math.comb(failures, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b và families phải là dict")
    if not a or set(a) != set(b) or set(a) != set(families):
        raise ValueError("a, b và families phải có cùng tập ID khác rỗng")
    if (not isinstance(iters, int) or isinstance(iters, bool)
            or iters < 1):
        raise ValueError("iters phải là int dương")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed phải là int")

    for task_id in sorted(a):
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("ID phải là chuỗi khác rỗng")
        for values in (a, b):
            value = values[task_id]
            if (not isinstance(value, (int, float)) or isinstance(value, bool)
                    or not math.isfinite(value)):
                raise ValueError("Giá trị metric phải là số hữu hạn")
        family = families[task_id]
        if not isinstance(family, str) or not family:
            raise ValueError("Tên họ phải là chuỗi khác rỗng")

    delta_by_family = {}
    for task_id in sorted(a):
        family = families[task_id]
        delta_by_family.setdefault(family, []).append(a[task_id] - b[task_id])

    rng = random.Random(seed)
    bootstrap_means = []
    for _ in range(iters):
        sampled = []
        for family in sorted(delta_by_family):
            family_deltas = delta_by_family[family]
            family_size = len(family_deltas)
            sampled.extend(family_deltas[rng.randrange(family_size)]
                           for _ in range(family_size))
        bootstrap_means.append(math.fsum(sampled) / len(sampled))

    bootstrap_means.sort()
    lo_index = math.ceil(0.025 * iters) - 1
    hi_index = math.ceil(0.975 * iters) - 1
    mean_delta = math.fsum(a[task_id] - b[task_id] for task_id in a) / len(a)
    return mean_delta, bootstrap_means[lo_index], bootstrap_means[hi_index]


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    if not rows:
        return {}

    if (not isinstance(k_list, (list, tuple)) or not k_list
            or len(set(k_list)) != len(k_list)):
        raise ValueError("k_list phải là dãy duy nhất các k")
    for k in k_list:
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("Mỗi k phải là int dương")

    grouped = {}
    pair_families = {}
    pair_rows = {}
    pair_sample_indices = set()

    required = ("checkpoint", "family", "id", "sample_idx", "greedy",
                "formatted", "truncated", "correct", "length")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict")
        if any(field not in row for field in required):
            raise ValueError("Thiếu trường bắt buộc")

        checkpoint = row["checkpoint"]
        family = row["family"]
        task_id = row["id"]
        sample_idx = row["sample_idx"]
        greedy = row["greedy"]
        formatted = row["formatted"]
        truncated = row["truncated"]
        correct = row["correct"]
        length = row["length"]

        if not isinstance(checkpoint, str) or not checkpoint:
            raise ValueError("checkpoint phải là chuỗi khác rỗng")
        if not isinstance(family, str) or not family:
            raise ValueError("family phải là chuỗi khác rỗng")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("id phải là chuỗi khác rỗng")
        if (not isinstance(sample_idx, int) or isinstance(sample_idx, bool)
                or sample_idx < 0):
            raise ValueError("sample_idx phải là int không âm")
        for flag in (greedy, formatted, truncated):
            if not isinstance(flag, bool):
                raise ValueError("greedy, formatted và truncated phải là bool")
        if (not isinstance(correct, int) or isinstance(correct, bool)
                or correct not in (0, 1)):
            raise ValueError("correct phải là int 0 hoặc 1")
        if (not isinstance(length, int) or isinstance(length, bool)
                or length < 0):
            raise ValueError("length phải là int không âm")

        pair = (checkpoint, task_id)
        if pair in pair_families and pair_families[pair] != family:
            raise ValueError("Cặp checkpoint và id phải có một họ duy nhất")
        pair_families[pair] = family
        pair_rows.setdefault(pair, []).append(row)

        sample_key = (checkpoint, task_id, sample_idx)
        if sample_key in pair_sample_indices:
            raise ValueError("sample_idx bị trùng trong cặp checkpoint và id")
        pair_sample_indices.add(sample_key)

        grouped.setdefault(checkpoint, {}).setdefault(family, []).append(row)

    for pair, rows_for_pair in pair_rows.items():
        greedy_count = sum(1 for row in rows_for_pair if row["greedy"])
        regular_count = sum(1 for row in rows_for_pair if not row["greedy"])
        if greedy_count != 1:
            raise ValueError("Mỗi cặp checkpoint và id phải có đúng một greedy")
        if regular_count < 1:
            raise ValueError("Mỗi cặp checkpoint và id phải có ít nhất một mẫu thường")
        for k in k_list:
            if k > regular_count:
                raise ValueError("k không được lớn hơn số mẫu thường của bất kỳ cặp")

    def score_rows(rows, family_rows=None):
        all_rows = rows
        regular_by_id = {}
        greedy_rows = []
        for row in all_rows:
            if row["greedy"]:
                greedy_rows.append(row)
            else:
                regular_by_id.setdefault(row["id"], []).append(row)

        result = {}
        if not regular_by_id:
            for k in k_list:
                result[f"pass_at_{k}"] = 0.0
        else:
            for k in k_list:
                estimates = []
                for task_id, task_rows in regular_by_id.items():
                    n = len(task_rows)
                    if k > n:
                        raise ValueError("k không được lớn hơn số mẫu thường của bất kỳ cặp")
                    c = sum(row["correct"] for row in task_rows)
                    estimates.append(pass_at_k(n, c, k))
                result[f"pass_at_{k}"] = math.fsum(estimates) / len(estimates)

        result["greedy_accuracy"] = (math.fsum(row["correct"] for row in greedy_rows)
                                     / len(greedy_rows) if greedy_rows else 0.0)
        result["format_rate"] = math.fsum(row["formatted"] for row in all_rows) / len(all_rows)
        result["truncation_rate"] = math.fsum(row["truncated"] for row in all_rows) / len(all_rows)
        result["mean_length"] = math.fsum(row["length"] for row in all_rows) / len(all_rows)
        return result

    summaries = {}
    for checkpoint in sorted(grouped):
        checkpoint_rows = [row for family_rows in grouped[checkpoint].values()
                           for row in family_rows]
        checkpoint_summary = score_rows(checkpoint_rows)
        by_family = {}
        for family in sorted(grouped[checkpoint]):
            by_family[family] = score_rows(grouped[checkpoint][family])
        checkpoint_summary["by_family"] = by_family
        summaries[checkpoint] = checkpoint_summary

    return summaries
