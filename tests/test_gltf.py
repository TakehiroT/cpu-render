import unittest

import numpy as np

from gltf import Model


class ModelTest(unittest.TestCase):
    def test_sparse_normalized_interleaved_accessor(self):
        model = Model.__new__(Model)
        model.data = bytes([0, 255, 0, 0, 128, 64, 0, 0, 1, 255, 32])
        model.doc = {
            "bufferViews": [
                {"byteLength": 8, "byteStride": 4},
                {"byteOffset": 8, "byteLength": 1},
                {"byteOffset": 9, "byteLength": 2},
            ],
            "accessors": [
                {
                    "bufferView": 0,
                    "type": "VEC2",
                    "componentType": 5121,
                    "normalized": True,
                    "count": 2,
                    "sparse": {
                        "count": 1,
                        "indices": {"bufferView": 1, "componentType": 5121},
                        "values": {"bufferView": 2},
                    },
                }
            ],
        }
        np.testing.assert_allclose(model.accessor(0), [[0, 1], [1, 32 / 255]])

    def test_skin_attribute_pairs(self):
        model = Model.__new__(Model)
        attr = {"JOINTS_0": 0, "WEIGHTS_0": 1}
        joints = np.zeros((3, 4), np.uint16)
        weights = np.ones((3, 4), np.float32)
        for j, w in (
            (joints[:2], weights),
            (joints, weights[:, :3]),
            (joints + 2, weights),
            (joints.astype(np.float32), weights),
        ):
            model.accessor = [j, w].__getitem__
            with self.assertRaises(ValueError):
                list(model.joint_weights(attr, 3, 2))
        with self.assertRaises(ValueError):
            list(model.joint_weights({"JOINTS_0": 0}, 3, 2))

    def test_morph_then_skin_without_mesh_transform_twice(self):
        model = Model.__new__(Model)
        mesh_world = np.eye(4)
        mesh_world[0, 3] = 100
        joint = np.diag([2.0, 1.0, 1.0, 1.0])
        joint[0, 3] = 7.0
        model.world = {0: mesh_world, 1: joint}
        model.doc = {
            "nodes": [{"mesh": 0, "skin": 0}, {}],
            "accessors": [{}] * 5 + [{"type": "MAT4", "componentType": 5126}],
            "skins": [{"joints": [1], "inverseBindMatrices": 5}],
            "meshes": [
                {
                    "weights": [0.5],
                    "primitives": [
                        {
                            "attributes": {
                                "POSITION": 0,
                                "NORMAL": 1,
                                "JOINTS_0": 2,
                                "WEIGHTS_0": 3,
                            },
                            "targets": [{"POSITION": 4}],
                        }
                    ],
                }
            ],
        }
        inverse_bind = np.eye(4)
        inverse_bind[0, 3] = -2
        arrays = [
            np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
            np.tile([1, 1, 0], (3, 1)),
            np.zeros((3, 4), np.uint16),
            np.tile([1, 0, 0, 0], (3, 1)),
            np.tile([1, 0, 0], (3, 1)),
            np.stack([inverse_bind.T.ravel(), np.eye(4).ravel()]),
        ]
        model.accessor = arrays.__getitem__
        pos, normal, *_ = next(model.primitives())
        np.testing.assert_allclose(pos, [[4, 0, 0], [6, 0, 0], [4, 1, 0]])
        np.testing.assert_allclose(normal, np.tile([1, 2, 0], (3, 1)) / np.sqrt(5))
