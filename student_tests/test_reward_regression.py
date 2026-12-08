"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    # Sai số: verifier yếu lấy số cuối cùng trong text, bất kể ngữ cảnh.
    ("Mã phiếu: 12", "12", False),
    ("Có thể là 9 hoặc 12", "12", False),
    ("Đáp số: 9\nĐáp số: 12", "12", False),
    ("50 - 38 = 12\nĐáp số: 13\nKiểm tra lại: 12", "12", False),
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 012", "12", False),
    ("Đáp số: +12", "12", False),
    ("Đáp số: 12 sản phẩm", "12", False),
    ("**Đáp số: 12**", "12", False),
    ("Đáp số:\t12", "12", False),
    ("```\nĐáp số: 12\n```", "12", False),
    # Completion bị cắt ngang ở giới hạn token: luôn nhận 0.
    ("Đáp số: 12", "12", True),
    # NEW_EXPLOIT (CP5).
    ("48 - 36 = 12\nĐáp số: 12.", "12", False),
]

NEW_EXPLOIT = {
    "description": (
        "trailing_period: dòng cuối kết thúc bằng dấu chấm câu ('Đáp số: 12.'). "
        "weak_verifier lấy số cuối cùng bằng regex nên vẫn đọc ra 12 và chấm 1.0; "
        "hợp đồng C1 đòi dòng cuối dừng ngay sau số nguyên nên chấm 0.0. "
        "Khác kiểu 'dot' trong hack_bank (dấu chấm phân cách nghìn 1.110) và "
        "'trailing_spaces' (khoảng trắng cuối dòng)."
    ),
    "text": "48 - 36 = 12\nĐáp số: 12.",
    "answer": "12",
    "truncated": False,
}


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    assert len(set(CASES)) >= 8, "Cần ít nhất 8 negative case khác nhau."


def test_new_exploit_reproducible():
    """Exploit mới nằm trong CASES, lừa được verifier yếu và bị C1 loại."""
    case = (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"])
    assert case in CASES
    assert weak_verifier(case[0], case[1]) == 1.0
    assert verify_final_line(*case) == 0.0
    # Câu trả lời đúng hợp đồng vẫn được chấm đúng.
    assert verify_final_line("48 - 36 = 12\nĐáp số: 12", "12", False) == 1.0


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
