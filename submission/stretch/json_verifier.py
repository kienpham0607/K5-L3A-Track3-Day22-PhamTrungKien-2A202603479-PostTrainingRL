"""Bonus S3: verifier cho đầu ra JSON có trường net_quantity.

Hợp đồng (chặt như C1, nhưng cho định dạng JSON):
- Toàn bộ completion (sau khi bỏ whitespace hai đầu) là đúng một object JSON.
- Object có đúng một khóa "net_quantity", khóa không được lặp.
- Giá trị là số nguyên JSON: không nhận bool (true/false), chuỗi ("12"),
  số thực (12.0, 1e1), null, NaN hay Infinity.
- Giá trị bằng answer (chuỗi số nguyên chuẩn C0). Completion bị cắt nhận 0.

Vì sao cần chặn từng ca:
- json.loads mặc định giữ giá trị cuối khi trùng khóa, nên
  '{"net_quantity": 9, "net_quantity": 12}' sẽ thành 12; đây là exploit kiểu
  'duplicate' của hack bank chuyển sang JSON.
- Trong Python bool là lớp con của int: True == 1, nên isinstance(True, int)
  là True. Phải kiểm type(value) is int.
- JSON 12.0 parse ra float 12.0 == 12; phải loại để hợp đồng là số nguyên.
"""

import json
import re

_CANONICAL_INT = re.compile(r"(?:0|-?[1-9][0-9]*)")
FIELD = "net_quantity"


class _DuplicateKey(ValueError):
    pass


def _no_duplicates(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _DuplicateKey(f"Khóa JSON bị lặp: {keys}")
    return dict(pairs)


def _reject_constant(name):
    raise ValueError(f"Hằng số JSON không hợp lệ: {name}")


def parse_json_answer(text: str) -> int | None:
    """Trả giá trị net_quantity nếu text đúng hợp đồng JSON, ngược lại None."""
    if not isinstance(text, str):
        return None
    try:
        value = json.loads(text.strip(), object_pairs_hook=_no_duplicates,
                           parse_constant=_reject_constant)
    except ValueError:  # gồm JSONDecodeError, khóa lặp, NaN/Infinity
        return None
    if not isinstance(value, dict) or set(value) != {FIELD}:
        return None
    quantity = value[FIELD]
    if type(quantity) is not int:  # loại bool, float, str, None
        return None
    return quantity


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    """1.0 nếu text đúng hợp đồng JSON và net_quantity == answer, ngược lại 0.0."""
    if (not isinstance(answer, str) or _CANONICAL_INT.fullmatch(answer) is None
            or type(truncated) is not bool or truncated):
        return 0.0
    quantity = parse_json_answer(text)
    return 1.0 if quantity is not None and quantity == int(answer) else 0.0
