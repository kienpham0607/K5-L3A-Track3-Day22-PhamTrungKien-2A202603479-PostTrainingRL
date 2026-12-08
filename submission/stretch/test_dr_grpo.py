"""Test bonus S4: ví dụ tính tay cho Dr. GRPO. Chạy: python -m pytest submission/stretch -q"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dr_grpo import dr_grpo_advantages, dr_grpo_aggregate, per_token_weight, surrogate_loss  # noqa: E402
from rlvr.objectives import aggregate_loss, group_advantages  # noqa: E402


def test_advantage_hand_1001():
    # mean = 0.5 -> A = r - 0.5. GRPO còn chia std mẫu = sqrt(1/3) ≈ 0.577 -> ±0.866.
    assert dr_grpo_advantages([1, 0, 0, 1], 4) == [0.5, -0.5, -0.5, 0.5]
    grpo, _ = group_advantages([1, 0, 0, 1], 4)
    assert grpo[0] == pytest.approx(0.8659, abs=1e-4)


def test_advantage_hand_hard_question():
    # Bài khó: chỉ 1/4 đúng. mean = 0.25, std mẫu = 0.5.
    # Dr. GRPO: [0.75, -0.25, -0.25, -0.25]
    # GRPO    : [1.5, -0.5, -0.5, -0.5]  (≈, vì + eps): khuếch đại gấp 2 do std nhỏ.
    assert dr_grpo_advantages([1, 0, 0, 0], 4) == [0.75, -0.25, -0.25, -0.25]
    grpo, _ = group_advantages([1, 0, 0, 0], 4)
    assert grpo == pytest.approx([1.5, -0.5, -0.5, -0.5], abs=1e-3)
    # Tỷ lệ GRPO/Dr = 1/std = 2: GRPO đổi độ lớn tín hiệu theo độ khó của bài.
    assert grpo[0] / 0.75 == pytest.approx(2.0, abs=1e-3)


def test_zero_std_group_still_zero():
    assert dr_grpo_advantages([1, 1, 1, 1], 4) == [0.0] * 4


def test_aggregate_hand_toy():
    # Cùng toy với CP2: token giữ lại = [-1] và [1, 1, 1]; B = 2, L_max = 4.
    # Dr. GRPO = (-1 + 1 + 1 + 1) / (2 * 4) = 2 / 8 = 0.25
    # GRPO     = mean(-1, mean(1,1,1)) = 0.0 ; DAPO = 2 / 4 = 0.5
    tokens, mask = [[-1], [1, 1, 1, 5]], [[1], [1, 1, 1, 0]]
    assert dr_grpo_aggregate(tokens, mask, 4) == 0.25
    assert aggregate_loss(tokens, mask, "grpo") == 0.0
    assert aggregate_loss(tokens, mask, "dapo") == 0.5


def test_length_bias_hand():
    # Hai completion SAI (A = -1), dài 2 và 8 token, B = 2, L_max = 8, ratio = 1.
    # GRPO: tổng phạt mỗi completion = n * 1/(B*n) = 1/2 cho cả hai, không phụ thuộc độ dài;
    #       mỗi token của câu dài chỉ bị phạt 1/16 so với 1/4 của câu ngắn.
    # Dr. GRPO: mỗi token 1/(2*8) = 1/16; câu dài bị phạt 8/16 = 0.5, câu ngắn 2/16 = 0.125.
    lengths = [2, 8]
    assert per_token_weight(lengths, "grpo", 8) == [0.25, 0.0625]
    assert per_token_weight(lengths, "dr_grpo", 8) == [0.0625, 0.0625]
    assert per_token_weight(lengths, "dapo", 8) == [0.1, 0.1]
    grpo_total = [n * w for n, w in zip(lengths, per_token_weight(lengths, "grpo", 8))]
    dr_total = [n * w for n, w in zip(lengths, per_token_weight(lengths, "dr_grpo", 8))]
    assert grpo_total == [0.5, 0.5]
    assert dr_total == [0.125, 0.5]


def test_surrogate_with_clip_hand():
    # Completion 1: A = +0.5, ratio [1.25, 1.0] -> token loss [-min(0.625, 0.6), -0.5] = [-0.6, -0.5]
    # Completion 2: A = -0.5, ratio [0.75]      -> token loss [-min(-0.375, -0.4)] = [0.4]
    # Dr. GRPO, L_max = 4, B = 2: (-0.6 - 0.5 + 0.4) / 8 = -0.0875
    loss = surrogate_loss([[1.25, 1.0], [0.75]], [0.5, -0.5], max_len=4)
    assert loss == pytest.approx(-0.0875)


def test_bad_args():
    with pytest.raises(ValueError):
        dr_grpo_aggregate([[1.0, 2.0]], [[1, 1]], 1)
    with pytest.raises(ValueError):
        dr_grpo_aggregate([[1.0]], [[2]], 4)
    with pytest.raises(ValueError):
        per_token_weight([2], "ppo")
