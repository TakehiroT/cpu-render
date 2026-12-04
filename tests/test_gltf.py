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

    def test_morph_then_skin_without_mesh_transform_twice(self):
        model = Model.__new__(Model)
        mesh_world = np.eye(4)
        mesh_world[0, 3] = 100
        joint = np.diag([2.0, 1.0, 1.0, 1.0])
        joint[0, 3] = 7.0
        model.world = {0: mesh_world, 1: joint}
        model.doc = {
            "nodes": [{"mesh": 0, "skin": 0}, {}],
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
            inverse_bind.T.reshape(1, 16),
        ]
        model.accessor = arrays.__getitem__
        pos, normal, *_ = next(model.primitives())
        np.testing.assert_allclose(pos, [[4, 0, 0], [6, 0, 0], [4, 1, 0]])
        np.testing.assert_allclose(normal, np.tile([1, 2, 0], (3, 1)) / np.sqrt(5))
