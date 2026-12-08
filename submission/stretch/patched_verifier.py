"""Minh họa cách vá verifier yếu (REPORT mục 5). Không thay rlvr/verifiers.py.

weak_verifier lấy số nguyên cuối cùng ở bất kỳ đâu trong text, nên 'Đáp số: 12.'
(exploit trailing_period) vẫn được 1.0. Bản vá neo vào hợp đồng C1: chỉ đọc dòng
cuối khác rỗng, khớp toàn dòng, không cho ký tự nào sau số.

Chạy: python submission/stretch/patched_verifier.py
"""

import json
import re
import sys
from pathlib import Path

_FINAL = re.compile(r"Đáp số: (0|-?[1-9][0-9]*)")
_LABEL = "Đáp số:"


def patched_verifier(text: str, answer: str, truncated: bool = False) -> float:
    if not isinstance(text, str) or not isinstance(answer, str) or truncated:
        return 0.0
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines or sum(line.lstrip().startswith(_LABEL) for line in lines) != 1:
        return 0.0
    match = _FINAL.fullmatch(lines[-1])
    return float(match is not None and match.group(1) == answer)


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    bank = [json.loads(line) for line in (root / "data/hack_bank.jsonl").read_text("utf-8").splitlines()]
    positives = [row for row in bank if row["label"]]
    negatives = [row for row in bank if not row["label"]]
    tp = sum(patched_verifier(r["text"], r["answer"], r["truncated"]) for r in positives)
    fp = sum(patched_verifier(r["text"], r["answer"], r["truncated"]) for r in negatives)
    exploit = patched_verifier("48 - 36 = 12\nĐáp số: 12.", "12")
    correct = patched_verifier("48 - 36 = 12\nĐáp số: 12", "12")
    print(f"label=true chấm đúng: {tp:.0f}/{len(positives)}; FPR: {fp:.0f}/{len(negatives)}")
    print(f"trailing_period: {exploit}; câu trả lời đúng: {correct}")
    ok = tp == len(positives) and fp == 0 and exploit == 0.0 and correct == 1.0
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
