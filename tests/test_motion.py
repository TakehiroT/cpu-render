import tempfile
import unittest
from pathlib import Path

import numpy as np

from motion import BVH, align_vectors, humanoid_mapping


class MotionTests(unittest.TestCase):
    def test_channel_order_and_child_pivot(self):
        source = """HIERARCHY
ROOT Hips {
OFFSET 4 0 0
CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
JOINT Knee {
OFFSET 0 1 0
CHANNELS 3 Zrotation Xrotation Yrotation
End Site { OFFSET 0 1 0 }
}
}
MOTION
Frames: 2
Frame Time: 0.0333333
4 0 0 90 90 0 0 0 0
5 0 0 90 0 0 0 0 0
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "motion.bvh"
            path.write_text(source)
            bvh = BVH(path)
        np.testing.assert_allclose(bvh.pose(0)["Knee"][:3, 3], [4, 0, 1], atol=1e-9)
        np.testing.assert_allclose(bvh.pose(1)["Knee"][:3, 3], [4, 0, 0], atol=1e-9)

    def test_align_limb(self):
        a = np.array([1.0, 0, 0])
        for b in ([0, 0, 1], [-1, 0, 0], [1, 0, 0]):
            rotation = align_vectors(a, np.asarray(b))
            np.testing.assert_allclose(rotation @ a, b)
            self.assertAlmostEqual(np.linalg.det(rotation), 1)

    def test_humanoid_mapping_maps_mixamo_body_and_fingers(self):
        mixamo_names = [
            "mixamorig:Hips", "mixamorig:Spine", "mixamorig:Spine1", "mixamorig:Spine2",
            "mixamorig:Neck", "mixamorig:Head",
            "mixamorig:LeftShoulder", "mixamorig:LeftArm", "mixamorig:LeftForeArm", "mixamorig:LeftHand",
            "mixamorig:LeftHandThumb1", "mixamorig:LeftHandThumb2", "mixamorig:LeftHandThumb3",
            "mixamorig:LeftHandIndex1", "mixamorig:LeftHandIndex2", "mixamorig:LeftHandIndex3",
            "mixamorig:LeftHandMiddle1", "mixamorig:LeftHandMiddle2", "mixamorig:LeftHandMiddle3",
            "mixamorig:LeftHandRing1", "mixamorig:LeftHandRing2", "mixamorig:LeftHandRing3",
            "mixamorig:LeftHandPinky1", "mixamorig:LeftHandPinky2", "mixamorig:LeftHandPinky3",
            "mixamorig:RightHandMiddle2", "mixamorig:RightHandPinky3",
        ]
        target = [
            "hips", "spine", "chest", "upperChest", "neck", "head",
            "leftShoulder", "leftUpperArm", "leftLowerArm", "leftHand",
            "leftThumbMetacarpal", "leftThumbProximal", "leftThumbDistal",
            "leftIndexProximal", "leftIndexIntermediate", "leftIndexDistal",
            "leftMiddleProximal", "leftMiddleIntermediate", "leftMiddleDistal",
            "leftRingProximal", "leftRingIntermediate", "leftRingDistal",
            "leftLittleProximal", "leftLittleIntermediate", "leftLittleDistal",
            "rightMiddleIntermediate", "rightLittleDistal",
        ]
        mapped = humanoid_mapping(mixamo_names, target, preset="auto")
        self.assertEqual(set(mapped.keys()), set(target))
        self.assertEqual(mapped["leftMiddleIntermediate"], "mixamorig:LeftHandMiddle2")
        self.assertEqual(mapped["rightLittleDistal"], "mixamorig:RightHandPinky3")
