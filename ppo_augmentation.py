import torch

from go2_symmetry import mirror_action_batch, mirror_observation_batch


def augment_go2_lr(env, obs=None, actions=None):
    """Augment Go2 observations and/or actions by appending left-right mirrored copies."""
    if obs is not None and actions is not None:
        if obs.batch_size[0] != actions.shape[0]:
            raise ValueError("observation and action batch sizes must match")

    if obs is not None:
        if set(obs.keys()) != {"policy"}:
            raise ValueError(f"only 'policy' observation group is supported, got {list(obs.keys())}")
        batch_size = obs["policy"].shape[0]
        obs_aug = obs.repeat(2)
        obs_aug["policy"][batch_size:] = mirror_observation_batch(obs["policy"])
    else:
        obs_aug = None

    if actions is not None:
        actions_aug = torch.cat([actions, mirror_action_batch(actions)], dim=0)
    else:
        actions_aug = None

    return obs_aug, actions_aug