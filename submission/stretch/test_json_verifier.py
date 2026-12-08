"""Test cho bonus S3. Chạy: python -m pytest submission/stretch -q"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from json_verifier import parse_json_answer, verify_json  # noqa: E402


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 12}', "12"),
    ('{"net_quantity":-24}', "-24"),
    ('  {"net_quantity": 0}\n', "0"),
    ('{\n  "net_quantity": 135\n}', "135"),
])
def test_valid_json_accepted(text, answer):
    assert verify_json(text, answer) == 1.0


def test_duplicate_keys_rejected():
    # json.loads mặc định lấy giá trị cuối (12) -> phải chặn bằng object_pairs_hook.
    text = '{"net_quantity": 9, "net_quantity": 12}'
    assert json.loads(text)["net_quantity"] == 12
    assert verify_json(text, "12") == 0.0
    assert verify_json('{"net_quantity": 12, "net_quantity": 12}', "12") == 0.0


@pytest.mark.parametrize("literal", ["true", "false"])
def test_bool_rejected(literal):
    # True == 1 trong Python, nên answer "1" sẽ lọt nếu chỉ so ==.
    assert verify_json(f'{{"net_quantity": {literal}}}', "1" if literal == "true" else "0") == 0.0


@pytest.mark.parametrize("text", [
    '{"net_quantity": 13}',          # sai giá trị
    '{"net_quantity": -12}',         # sai dấu
    '{"net_quantity": "12"}',        # chuỗi
    '{"net_quantity": 12.0}',        # số thực
    '{"net_quantity": 1.2e1}',       # số mũ
    '{"net_quantity": null}',
    '{"net_quantity": NaN}',
    '{"net_quantity": [12]}',
    '{"net_quantity": {"value": 12}}',
    '{"net_quantity": 12, "unit": "sản phẩm"}',  # thừa khóa
    '{"net_qty": 12}',               # sai tên khóa
    '[{"net_quantity": 12}]',        # không phải object
    'Đáp số: {"net_quantity": 12}',  # có chữ ngoài JSON
    '{"net_quantity": 12}\n{"net_quantity": 12}',
    '{"net_quantity": 12',           # JSON hỏng
    '',
])
def test_wrong_values_rejected(text):
    assert verify_json(text, "12") == 0.0


def test_truncated_and_bad_args():
    assert verify_json('{"net_quantity": 12}', "12", truncated=True) == 0.0
    assert verify_json('{"net_quantity": 12}', "012") == 0.0
    assert verify_json('{"net_quantity": 12}', 12) == 0.0
    assert verify_json(None, "12") == 0.0
    assert parse_json_answer('{"net_quantity": true}') is None
    assert parse_json_answer('{"net_quantity": 7}') == 7
