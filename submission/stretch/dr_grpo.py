"""Bonus S4: biến thể objective Dr. GRPO ("GRPO Done Right", Liu và cộng sự, 2025).

GRPO có hai phép chuẩn hóa gây thiên lệch:
1. Chia advantage cho std của nhóm: nhóm gần đồng điểm (bài quá dễ hoặc quá khó,
   std nhỏ) bị khuếch đại, tức thiên lệch theo độ khó của câu hỏi.
2. Lấy trung bình loss trong từng completion (chia cho |o_i|): mỗi token của
   completion dài có trọng số nhỏ hơn, nên câu trả lời SAI mà dài bị phạt nhẹ hơn
   trên mỗi token, tức thiên lệch theo độ dài.

Dr. GRPO bỏ cả hai:
    A_i  = r_i - mean(r_nhóm)                       (không chia std)
    loss = sum_{i,t có mask} l_{i,t} / (B * L_max)  (hằng số chuẩn hóa cố định)
B là số completion trong batch, L_max là max_completion_length (128 trong bài).
TRL 1.19 có sẵn: loss_type="dr_grpo", scale_rewards="none".

File này chỉ dùng thư viện chuẩn và tái dùng code CP2 trong rlvr/objectives.py.
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rlvr.objectives import aggregate_loss, clipped_token_loss, group_advantages  # noqa: E402


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Advantage của Dr. GRPO: chỉ trừ trung bình nhóm, không chia std."""
    advantages, _ = group_advantages(rewards, G, scale="none")
    return advantages


def dr_grpo_aggregate(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Tổng loss các token có mask=1 chia cho (số completion × max_len)."""
    if type(max_len) is not int or max_len <= 0:
        raise ValueError("max_len phải là int dương.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là list cùng độ dài.")
    total = []
    for losses, flags in zip(per_token, mask):
        if not isinstance(losses, list) or not isinstance(flags, list) or len(losses) != len(flags):
            raise ValueError("Mỗi hàng per_token và mask phải cùng độ dài.")
        if len(losses) > max_len:
            raise ValueError("Completion dài hơn max_len.")
        if not all(type(f) is int and f in (0, 1) for f in flags):
            raise ValueError("mask chỉ gồm 0 hoặc 1.")
        if not all(type(v) in (int, float) and math.isfinite(v) for v in losses):
            raise ValueError("Token loss phải hữu hạn.")
        total.extend(v for v, f in zip(losses, flags) if f == 1)
    if not per_token:
        return 0.0
    return math.fsum(total) / (len(per_token) * max_len)


def per_token_weight(lengths: list[int], loss_type: str, max_len: int = 128) -> list[float]:
    """Trọng số gradient của MỘT token thuộc completion i trong loss gộp.

    grpo:    1 / (B * |o_i|)
    dapo:    1 / sum_j |o_j|
    dr_grpo: 1 / (B * max_len)
    """
    B = len(lengths)
    if loss_type == "grpo":
        return [1 / (B * n) for n in lengths]
    if loss_type == "dapo":
        return [1 / sum(lengths)] * B
    if loss_type == "dr_grpo":
        return [1 / (B * max_len)] * B
    raise ValueError("loss_type phải là grpo, dapo hoặc dr_grpo.")


def surrogate_loss(ratios: list[list[float]], advantages: list[float], max_len: int,
                   eps_low: float = 0.2, eps_high: float = 0.2) -> float:
    """Loss Dr. GRPO của một batch: clip như GRPO, gộp theo hằng số B * max_len."""
    per_token = [[clipped_token_loss(r, a, eps_low, eps_high) for r in row]
                 for row, a in zip(ratios, advantages)]
    mask = [[1] * len(row) for row in ratios]
    return dr_grpo_aggregate(per_token, mask, max_len)


if __name__ == "__main__":
    print("Advantage [1,0,0,1]  GRPO :", [round(a, 4) for a in group_advantages([1, 0, 0, 1], 4)[0]])
    print("                     DrGRPO:", dr_grpo_advantages([1, 0, 0, 1], 4))
    print("Advantage [1,0,0,0]  GRPO :", [round(a, 4) for a in group_advantages([1, 0, 0, 0], 4)[0]])
    print("                     DrGRPO:", dr_grpo_advantages([1, 0, 0, 0], 4))
    tokens, mask = [[-1], [1, 1, 1, 5]], [[1], [1, 1, 1, 0]]
    print("Gộp loss toy  grpo:", aggregate_loss(tokens, mask, "grpo"),
          " dapo:", aggregate_loss(tokens, mask, "dapo"),
          " dr_grpo(L=4):", dr_grpo_aggregate(tokens, mask, 4))
