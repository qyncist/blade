"""The tokyo bout must keep the constants the published results were measured with.

A second bout gets its own directories. The lunge rules stay on the shared config.
"""
import unittest

import numpy as np

from fencing_cv.bouts import BOUTS, Bout, PisteColor, TOKYO
import fencing_cv.config as C


class TokyoConstants(unittest.TestCase):
    def setUp(self):
        C.activate("tokyo")

    def test_footage_and_names(self):
        self.assertEqual(C.BOUT_ID, "tokyo")
        self.assertEqual(C.SOURCE_URL, "https://www.youtube.com/watch?v=j8BWUpctZX4")
        self.assertEqual(C.WINDOW, (550.0, 695.0))
        self.assertEqual(C.SEGMENTS, ((558.4, 569.96), (595.5, 611.34), (629.0, 640.88)))
        self.assertEqual(C.LEFT_NAME, "CANNONE")
        self.assertEqual(C.RIGHT_NAME, "SIKLÓSI")
        self.assertEqual(C.LEFT_FLAG, "FRA")
        self.assertEqual(C.RIGHT_FLAG, "HUN")
        self.assertEqual(C.DATA, C.ROOT / "data")
        self.assertEqual(C.OUT, C.ROOT / "outputs")

    def test_frame_and_calibration_match_the_old_literals(self):
        # These used to be written inline: mid-frame 640, cut-off at x > 1276,
        # on-guard lines at 220 and 1074 in frame 27, 4 m apart.
        self.assertEqual(C.FRAME_WIDTH, 1280)
        self.assertEqual(C.FRAME_MID_X, 640.0)
        self.assertEqual(C.EDGE_MARGIN, 4)
        self.assertEqual(C.EDGE_X, 1276)
        self.assertEqual(C.CALIB_FRAME, 27)
        self.assertEqual(C.CALIB_LINES_PX, (220.0, 1074.0))
        self.assertEqual(C.CALIB_LINES_M, 4.0)
        self.assertEqual(TOKYO.frame_mid_x, 640.0)
        self.assertEqual(TOKYO.edge_x, 1276)

    def test_shared_thresholds_are_unchanged(self):
        self.assertEqual(C.LUNGE_SPREAD_GAIN, 0.30)
        self.assertEqual(C.LUNGE_WINDOW, 0.32)
        self.assertEqual(C.LUNGE_FOOT_SPEED, 2.0)
        self.assertEqual(C.LUNGE_HIP_SPEED, 1.8)
        self.assertEqual(C.LUNGE_MIN_SPREAD, 1.28)
        self.assertEqual(C.LUNGE_MIN_GAP, 0.7)
        self.assertEqual(C.MOVE_SPEED, 0.35)
        self.assertEqual(C.MAX_JUMP_PX, 220)
        self.assertEqual(C.SOLID_LINES_M, [-7.0, -5.0, -2.0, 2.0, 5.0, 7.0])

    def test_demo_strings_match_the_tokyo_video(self):
        self.assertEqual(C.VIDEO_KICKER, "TRACKING AN OLYMPIC FINAL")
        self.assertEqual(
            C.VIDEO_SUBTITLE,
            "YOLO11-pose + ByteTrack on broadcast footage · Tokyo 2020 men's épée final",
        )
        self.assertEqual(
            C.VIDEO_FOOTER,
            "Footage: Olympic Games (YouTube) · Tokyo 2020 men's épée individual final",
        )
        self.assertEqual(C.DIAGRAM_RGB, (120, 52, 74))
        self.assertEqual(C.DIAGRAM_END_RGB, (90, 40, 58))

    def test_tokyo_piste_mask_matches_the_old_pink_gate(self):
        rng = np.random.default_rng(0)
        hsv = np.empty((40, 50, 3), dtype=np.float64)
        hsv[..., 0] = rng.integers(0, 180, size=(40, 50))
        hsv[..., 1] = rng.integers(0, 256, size=(40, 50))
        hsv[..., 2] = rng.integers(0, 256, size=(40, 50))
        literal = ((hsv[..., 0] > 150) | (hsv[..., 0] < 8)) & (hsv[..., 1] > 40) & (hsv[..., 2] > 80)
        self.assertTrue(np.array_equal(C.PISTE_COLOR.mask(hsv), literal))
        # Hue 150 is excluded by H > 150. Hue 8 is excluded by H < 8.
        edge = np.zeros((1, 2, 3), dtype=np.float64)
        edge[..., 1] = 200
        edge[..., 2] = 200
        edge[0, 0, 0] = 150
        edge[0, 1, 0] = 8
        self.assertFalse(C.PISTE_COLOR.mask(edge).any())


class OtherBout(unittest.TestCase):
    def tearDown(self):
        BOUTS.pop("sample", None)
        C.activate("tokyo")

    def test_other_bout_gets_its_own_dirs_and_does_not_move_the_rules(self):
        BOUTS["sample"] = Bout(
            id="sample",
            source_url="https://example.invalid/bout",
            source_title="sample",
            source_channel="sample",
            label="sample bout",
            window=(0.0, 10.0),
            segments=((1.0, 4.0),),
            left_name="LEFT",
            right_name="RIGHT",
            left_flag="L",
            right_flag="R",
            frame_width=1920,
            piste_color=PisteColor(hue_ranges=((100, 140),)),
            calib_frame=10,
            calib_lines_px=(100.0, 900.0),
        )
        C.activate("sample")
        self.assertEqual(C.DATA, C.ROOT / "data" / "sample")
        self.assertEqual(C.OUT, C.ROOT / "outputs" / "sample")
        self.assertEqual(C.FRAME_WIDTH, 1920)
        self.assertEqual(C.FRAME_MID_X, 960.0)
        self.assertEqual(C.EDGE_X, 1916)
        self.assertEqual(C.CALIB_FRAME, 10)
        self.assertEqual(C.PISTE_COLOR.hue_ranges, ((100, 140),))
        self.assertEqual(C.LUNGE_FOOT_SPEED, 2.0)
        self.assertEqual(C.LUNGE_MIN_SPREAD, 1.28)
        self.assertEqual(C.MOVE_SPEED, 0.35)
        self.assertEqual(C.MAX_JUMP_PX, 220)

        hsv = np.zeros((1, 1, 3), dtype=np.float64)
        hsv[0, 0] = (120, 200, 200)  # blue-green hue, inside (100, 140), not Tokyo pink
        self.assertTrue(bool(C.PISTE_COLOR.mask(hsv)[0, 0]))
        self.assertFalse(bool(TOKYO.piste_color.mask(hsv)[0, 0]))

    def test_unknown_bout_is_rejected_without_changing_tokyo(self):
        with self.assertRaises(SystemExit):
            C.activate("no-such-bout")
        self.assertEqual(C.BOUT_ID, "tokyo")
        self.assertEqual(C.DATA, C.ROOT / "data")


if __name__ == "__main__":
    unittest.main()
