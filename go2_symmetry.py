"""Go2 left-right symmetry for flat Python sequences and PyTorch batches."""
from typing import Sequence

import torch


# Action layout: hip, thigh, calf; each group is FL, FR, RL, RR.
# Read output index i from this input index.
_ACTION_SOURCE = (1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10)


def mirror_action(action: Sequence[float]) -> list[float]:
    """Mirror one 12-value action without changing the input."""
    if len(action) != 12:
        raise ValueError("expected 12 action values")

    mirrored = [action[source] for source in _ACTION_SOURCE]
    for i in range(4):  # Only hips change sign.
        mirrored[i] = -mirrored[i]
    return mirrored


def mirror_observation(obs: Sequence[float]) -> list[float]:
    """Mirror one 48-value observation without changing the input."""
    if len(obs) != 48:
        raise ValueError("expected 48 observation values")

    mirrored = list(obs)

    # 1. 前 12 维（机身速度和指令）：只把涉及“左右”的下标取反
    # 1:vy, 3:wx, 5:wz, 7:gy, 10:vy_cmd, 11:wz_cmd
    for i in (1, 3, 5, 7, 10, 11):
        mirrored[i] = -mirrored[i]

    # 2. 后 36 维（三段关节数据）：直接复用写好的 mirror_action 规则
    mirrored[12:24] = mirror_action(obs[12:24])  # 相对关节角 joint_pos_rel
    mirrored[24:36] = mirror_action(obs[24:36])  # 关节速度 joint_vel_rel
    mirrored[36:48] = mirror_action(obs[36:48])  # 上一拍原始动作 last_action
    return mirrored


def mirror_action_batch(actions: torch.Tensor) -> torch.Tensor:
    """Mirror a batch of 12-value actions (shape [..., 12]) without mutating input."""
    if actions.shape[-1] != 12:
        raise ValueError("expected last dimension of size 12")

    source_indices = torch.tensor(_ACTION_SOURCE, device=actions.device, dtype=torch.long)
    mirrored = actions[..., source_indices].clone()
    mirrored[..., :4] = -mirrored[..., :4]  # 只把最后一维的前 4 个 hip 取反
    return mirrored


def mirror_observation_batch(obs: torch.Tensor) -> torch.Tensor:
    """Mirror a batch of 48-value observations (shape [..., 48]) without mutating input."""
    if obs.shape[-1] != 48:
        raise ValueError("expected last dimension of size 48")

    mirrored = obs.clone()

    # 1. 前 12 维里涉及“左右”的 6 列沿最后一维取反
    # 1:vy, 3:wx, 5:wz, 7:gy, 10:vy_cmd, 11:wz_cmd
    for i in (1, 3, 5, 7, 10, 11):
        mirrored[..., i] = -mirrored[..., i]

    # 2. 后 36 维的三段关节块，直接复用批量版 mirror_action_batch
    mirrored[..., 12:24] = mirror_action_batch(obs[..., 12:24])
    mirrored[..., 24:36] = mirror_action_batch(obs[..., 24:36])
    mirrored[..., 36:48] = mirror_action_batch(obs[..., 36:48])
    return mirrored
