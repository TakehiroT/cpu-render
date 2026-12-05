"""位置だけを変えた被写体と、本当に輝度が変わる映像を区別する。"""

import unittest
import numpy as np

from temporal_quality import LuminanceMeter


class TemporalQualityTests(unittest.TestCase):
    def image(self):
        return np.full((128, 128, 3), 40, np.uint8)

    def test_translating_subject_keeps_luminance_distribution(self):
        meter = LuminanceMeter()
        for frame in range(18):
            rgb = self.image()
            x = 6 + frame * 4
            rgb[40:82, x : x + 26] = [190, 145, 110]
            rgb[40:46, x : x + 26] = [110, 80, 50]
            meter.update(rgb, frame)
        report = meter.report()
        self.assertEqual(report["flaggedFrames"], [])
        self.assertLess(report["maximumResidual"], 0.03)

    def test_global_flash_and_local_flash_are_detected(self):
        for local in (False, True):
            with self.subTest(local=local):
                meter = LuminanceMeter()
                for frame in range(12):
                    rgb = self.image()
                    if frame == 6:
                        if local:
                            rgb[36:72, 40:76] = 230
                        else:
                            rgb[:] = 230
                    meter.update(rgb, frame)
                self.assertIn(6, meter.report()["flaggedFrames"])

    def test_a_cut_resets_both_temporal_differences(self):
        meter = LuminanceMeter()
        samples = []
        for frame in range(9):
            rgb = self.image()
            if frame == 3:
                rgb[:] = 60
            elif frame >= 4:
                rgb[:] = 230
            samples.append(meter.update(rgb, frame, cut=frame == 4))
        self.assertGreater(samples[3]["meanDelta"], 0.05)
        self.assertIsNone(samples[4]["meanDelta"])
        self.assertIsNone(samples[4]["distributionResidual"])
        self.assertIsNone(samples[5]["distributionResidual"])
        self.assertAlmostEqual(samples[6]["distributionResidual"], 0.0)
        self.assertEqual(meter.report()["flaggedFrames"], [])
