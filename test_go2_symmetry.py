import unittest
import torch

from go2_symmetry import (
    mirror_action,
    mirror_action_batch,
    mirror_observation,
    mirror_observation_batch,
)

class TestMirrorAction(unittest.TestCase):
    def test_left_front_hip_moves_to_right_front_and_flips_sign(self):
        action = [0.0] * 12
        action[0] = 1.0  # FL hip
        expected = [0.0] * 12
        expected[1] = -1.0  # FR hip

        self.assertEqual(mirror_action(action), expected)

    def test_other_single_joint_inputs(self):
        # Explicit expectations: do not import the implementation's index table.
        cases = (
            (1, 0, -1.0), (2, 3, -1.0), (3, 2, -1.0),  # hip
            (4, 5, 1.0), (5, 4, 1.0), (6, 7, 1.0), (7, 6, 1.0),  # thigh
            (8, 9, 1.0), (9, 8, 1.0), (10, 11, 1.0), (11, 10, 1.0),  # calf
        )
        for source, target, sign in cases:
            with self.subTest(source=source, target=target):
                action = [0.0] * 12
                action[source] = 1.0
                expected = [0.0] * 12
                expected[target] = sign
                self.assertEqual(mirror_action(action), expected)

    def test_twice_restores_action_and_does_not_mutate_input(self):
        action = [float(i - 5) for i in range(12)]
        original = action.copy()
        mirrored = mirror_action(action)

        self.assertEqual(action, original)
        self.assertIsNot(mirrored, action)
        self.assertEqual(mirror_action(mirrored), original)

    def test_rejects_wrong_length(self):
        with self.assertRaises(ValueError):
            mirror_action([0.0] * 11)

class TestMirrorObservation(unittest.TestCase):
    def test_velocity_command(self):
        obs = [0.0] * 48
        obs[9:12] = [0.8, 0.1, 0.2]

        expected = [0.0] * 48
        expected[9:12] = [0.8, -0.1, -0.2]

        self.assertEqual(mirror_observation(obs), expected)

    def test_body_observations(self):
        obs = [0.0] * 48
        obs[:9] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]

        expected = [0.0] * 48
        expected[:9] = [1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0]

        self.assertEqual(mirror_observation(obs), expected)

    def test_joint_blocks(self):
        obs = [0.0] * 48
        obs[12] = 1.0  # joint_pos_rel 的 FL_hip
        obs[24] = 2.0  # joint_vel_rel 的 FL_hip
        obs[36] = 3.0  # last_action   的 FL_hip

        expected = [0.0] * 48
        expected[13] = -1.0  # 应落到 FR_hip 且取反
        expected[25] = -2.0
        expected[37] = -3.0

        self.assertEqual(mirror_observation(obs), expected)

class TestMirrorActionBatch(unittest.TestCase):
    def test_batch_matches_single_action_and_does_not_mutate_input(self):
        rows = [
            [float(i - 5) for i in range(12)],
            [float(11 - i) * 0.5 for i in range(12)],
        ]
        actions = torch.tensor(rows, dtype=torch.float32)
        original = actions.clone()

        mirrored = mirror_action_batch(actions)

        self.assertEqual(mirrored.shape, actions.shape)
        self.assertTrue(torch.equal(actions, original))  # 确认输入没被改动
        for row_idx, row in enumerate(rows):
            expected_row = torch.tensor(mirror_action(row), dtype=torch.float32)
            self.assertTrue(torch.allclose(mirrored[row_idx], expected_row))

class TestMirrorObservationBatch(unittest.TestCase):
    def test_batch_matches_single_observation_and_does_not_mutate_input(self):
        rows = [
            [float(i - 20) * 0.25 for i in range(48)],
            [float(47 - i) * 0.1 - 1.5 for i in range(48)],
        ]
        obs = torch.tensor(rows, dtype=torch.float32)
        original = obs.clone()

        mirrored = mirror_observation_batch(obs)

        self.assertEqual(mirrored.shape, obs.shape)
        self.assertEqual(mirrored.dtype, obs.dtype)
        self.assertTrue(torch.equal(obs, original))  # 确认输入没被改动
        for row_idx, row in enumerate(rows):
            expected_row = torch.tensor(mirror_observation(row), dtype=torch.float32)
            self.assertTrue(torch.allclose(mirrored[row_idx], expected_row))