"""Split tasks and calibrate offline group sampling."""

import json

from .prompting import prompt_hash


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là chuỗi")

    position = 0

    def skip_space() -> None:
        nonlocal position
        while position < len(expr) and expr[position].isspace():
            position += 1

    def parse_integer() -> str:
        nonlocal position
        skip_space()
        negative = False
        if position < len(expr) and expr[position] == "-":
            negative = True
            position += 1
            if position >= len(expr) or expr[position] not in "0123456789":
                raise ValueError("Dấu trừ chỉ được đứng liền trước số nguyên")

        if position >= len(expr) or expr[position] not in "0123456789":
            raise ValueError("Biểu thức chỉ được chứa số nguyên thập phân")

        start = position
        while position < len(expr) and expr[position] in "0123456789":
            position += 1
        value = int(expr[start:position])
        if negative:
            value = -value
        return str(value)

    def parse_primary() -> str:
        nonlocal position
        skip_space()
        if position >= len(expr):
            raise ValueError("Thiếu toán hạng")

        if expr[position] == "(":
            position += 1
            value = parse_additive()
            skip_space()
            if position >= len(expr) or expr[position] != ")":
                raise ValueError("Thiếu ngoặc đóng")
            position += 1
            return value

        return parse_integer()

    def parse_multiplicative() -> str:
        nonlocal position
        left = parse_primary()
        while True:
            skip_space()
            if position >= len(expr) or expr[position] != "*":
                return left
            position += 1
            right = parse_primary()
            left, right = sorted((left, right))
            left = f"({left}*{right})"

    def parse_additive() -> str:
        nonlocal position
        left = parse_multiplicative()
        while True:
            skip_space()
            if position >= len(expr) or expr[position] not in "+-":
                return left
            operator = expr[position]
            position += 1
            right = parse_multiplicative()
            if operator == "+":
                left, right = sorted((left, right))
                left = f"({left}+{right})"
            else:
                left = f"({left}-{right})"

    result = parse_additive()
    skip_space()
    if position != len(expr):
        raise ValueError("Ký tự hoặc toán tử không hợp lệ")
    return result
    


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là danh sách")
    if not isinstance(heldout_families, tuple):
        raise ValueError("heldout_families phải là tuple")

    heldout_set = set()
    for family in heldout_families:
        if not isinstance(family, str) or not family:
            raise ValueError("Tên họ held-out phải là chuỗi khác rỗng")
        heldout_set.add(family)

    candidates = []
    split_priority = {"train_pool": 0, "dev": 1, "heldout": 2}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict")

        for field in ("id", "family", "expr", "prompt", "split"):
            if field not in row:
                raise ValueError("Dòng thiếu trường bắt buộc")

        row_id = row["id"]
        family = row["family"]
        expr = row["expr"]
        prompt = row["prompt"]
        split = row["split"]

        if not isinstance(row_id, str) or not row_id:
            raise ValueError("id phải là chuỗi khác rỗng")
        if not isinstance(family, str) or not family:
            raise ValueError("family phải là chuỗi khác rỗng")
        if not isinstance(expr, str):
            raise ValueError("expr phải là chuỗi")
        if not isinstance(prompt, list):
            raise ValueError("prompt phải là danh sách message")
        if not isinstance(split, str):
            raise ValueError("split phải là chuỗi")

        for message in prompt:
            if not isinstance(message, dict):
                raise ValueError("Mỗi message phải là dict")
            if not isinstance(message.get("role"), str):
                raise ValueError("role của message phải là chuỗi")
            if not isinstance(message.get("content"), str):
                raise ValueError("content của message phải là chuỗi")

        effective_split = "heldout" if family in heldout_set else split
        if effective_split not in split_priority:
            raise ValueError("split sai")
        if family not in heldout_set and effective_split not in ("train_pool", "dev"):
            raise ValueError("Họ không thuộc held-out chỉ được vào train_pool hoặc dev")

        fingerprint = expr_fingerprint(expr)
        prompt_sha = prompt_hash(prompt)
        canonical = json.dumps(row, ensure_ascii=False, sort_keys=True)
        candidates.append((row_id, -split_priority[effective_split], canonical,
                           effective_split, prompt_sha, fingerprint, row))

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))

    result = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids = set()
    seen_prompts = set()
    seen_fingerprints = set()

    for row_id, _priority, _canonical, split, prompt_sha, fingerprint, row in candidates:
        if row_id in seen_ids:
            continue
        if prompt_sha in seen_prompts or fingerprint in seen_fingerprints:
            continue

        seen_ids.add(row_id)
        seen_prompts.add(prompt_sha)
        seen_fingerprints.add(fingerprint)
        result[split].append(row)

    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if not isinstance(p, float) or not (0 <= p <= 1):
        raise ValueError("p phải là số thực trong [0, 1]")
    if not isinstance(G, int) or G < 1:
        raise ValueError("G phải là int ít nhất 1")

    if p == 0.0 or p == 1.0 or G == 1:
        return 1.0
    else:
        return p**G + (1 - p)**G


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise ValueError("n phải là int không âm")
    if (not isinstance(lo, int) or isinstance(lo, bool) or
            not isinstance(hi, int) or isinstance(hi, bool)):
        raise ValueError("lo và hi phải là int")
    if not 0 <= lo <= hi <= 8:
        raise ValueError("lo và hi phải thỏa 0 <= lo <= hi <= 8")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool")
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là danh sách")

    seen_ids = set()
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrates phải là dict")
        row_id = row.get("id")
        family = row.get("family")
        c = row.get("c")

        if not isinstance(row_id, str) or not row_id:
            raise ValueError("id phải là chuỗi khác rỗng")
        if row_id in seen_ids:
            raise ValueError("ID passrates bị trùng")
        seen_ids.add(row_id)
        if not isinstance(family, str) or not family:
            raise ValueError("family phải là chuỗi khác rỗng")
        if not isinstance(c, int) or isinstance(c, bool) or not 0 <= c <= 8:
            raise ValueError("c phải là int trong [0, 8]")
        if "n" in row:
            sample_size = row["n"]
            if (not isinstance(sample_size, int) or isinstance(sample_size, bool)
                    or sample_size != 8):
                raise ValueError("n tùy chọn của passrate phải bằng 8")

    if n == 0:
        return []

    eligible = [row for row in passrates if lo <= row["c"] <= hi]
    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError("Không đủ dòng passrate trong miền lọc")

    if not per_family:
        return [row["id"] for row in eligible[:n]]

    by_family = {}
    for row in eligible:
        by_family.setdefault(row["family"], []).append(row)

    selected = []
    family_names = sorted(by_family)
    while len(selected) < n:
        exhausted = True
        for family in family_names:
            rows = by_family[family]
            if rows:
                exhausted = False
                selected.append(rows.pop(0)["id"])
                if len(selected) == n:
                    break
        if exhausted:
            break

    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not isinstance(G, int) or isinstance(G, bool) or G < 1:
        raise ValueError("G phải là int ít nhất 1")
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là danh sách")
    if not isinstance(ids, list):
        raise ValueError("ids phải là danh sách")

    by_id = {}
    seen_input_ids = set()
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrates phải là dict")
        row_id = row.get("id")
        family = row.get("family")
        c = row.get("c")

        if not isinstance(row_id, str) or not row_id:
            raise ValueError("id phải là chuỗi khác rỗng")
        if row_id in seen_input_ids:
            raise ValueError("ID passrates bị trùng")
        seen_input_ids.add(row_id)
        if not isinstance(family, str) or not family:
            raise ValueError("family phải là chuỗi khác rỗng")
        if not isinstance(c, int) or isinstance(c, bool) or not 0 <= c <= 8:
            raise ValueError("c phải là int trong [0, 8]")
        if "n" in row:
            sample_size = row["n"]
            if (not isinstance(sample_size, int) or isinstance(sample_size, bool)
                    or sample_size != 8):
                raise ValueError("n tùy chọn của passrate phải bằng 8")
        by_id[row_id] = c

    seen_requested_ids = set()
    requested = []
    for row_id in ids:
        if not isinstance(row_id, str) or not row_id:
            raise ValueError("ID yêu cầu phải là chuỗi khác rỗng")
        if row_id in seen_requested_ids:
            raise ValueError("ID yêu cầu bị trùng")
        seen_requested_ids.add(row_id)
        if row_id not in by_id:
            raise ValueError("Thiếu passrate cho ID yêu cầu")
        requested.append(row_id)

    if not requested:
        return 0.0

    probabilities = [zero_std_prob(by_id[row_id] / 8, G) for row_id in requested]
    return sum(probabilities) / len(probabilities)
