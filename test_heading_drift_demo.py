import math
import unittest

from heading_drift_demo import analyze, sideways_components


def row(time, heading, velocity, resets=0):
    return {"time_s": time, "heading_rad": heading,
            "world_vxy_mps": velocity, "resets_before_sample": resets}


class TestHeadingDrift(unittest.TestCase):
    def test_rotated_forward_motion_can_drift_without_lateral_velocity(self):
        h = -math.pi / 6
        terms = sideways_components(math.cos(h), math.sin(h), h, 0.0)
        self.assertAlmostEqual(terms[0], -0.5)
        self.assertAlmostEqual(terms[1], 0.0)
        self.assertAlmostEqual(terms[2], -0.5)

    def test_sideways_motion_needs_no_heading_error(self):
        h = math.pi / 2
        terms = sideways_components(1.0, 0.0, h, h)
        self.assertAlmostEqual(terms[0], 0.0)
        self.assertAlmostEqual(terms[1], -1.0)
        self.assertAlmostEqual(terms[2], -1.0)

    def test_integration_uses_intervals_and_wraps_yaw(self):
        rows = [row(0, 0, (0, 0)), row(2, math.radians(179), (0, 1)),
                row(2.5, math.radians(-179), (0, 3))]
        report = analyze(rows)
        self.assertEqual((report.start_s, report.end_s), (2, 2.5))
        self.assertAlmostEqual(report.direct_m, 1.0)
        self.assertAlmostEqual(report.forward_term_m + report.lateral_term_m, 1.0)
        self.assertAlmostEqual(math.degrees(report.heading_change_rad), 2.0)

    def test_rejects_reset_and_nonmonotonic_time(self):
        with self.assertRaisesRegex(ValueError, "reset"):
            analyze([row(0, 0, (0, 0)), row(2, 0, (0, 0), 1), row(3, 0, (0, 0), 1)])
        with self.assertRaisesRegex(ValueError, "严格递增"):
            analyze([row(2, 0, (0, 0)), row(2, 0, (0, 0))])
