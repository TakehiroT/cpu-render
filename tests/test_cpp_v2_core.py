"""C++ v2 コア (libraster.so) の ABI・決定論・機能単体テスト。"""

import ctypes as ct
import math
import unittest

import numpy as np

import gltf
import ibl
import lighting
import reflection
import render


def _identity_mvp():
    return np.eye(4, dtype=np.float64)


def _perspective_mvp(eye, target, up=(0.0, 1.0, 0.0), fov_deg=50.0, aspect=1.0, near=0.1, far=50.0):
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    f = target - eye
    f = f / np.linalg.norm(f)
    s = np.cross(f, up)
    s = s / np.linalg.norm(s)
    u = np.cross(s, f)
    view = np.eye(4, dtype=np.float64)
    view[0, :3] = s
    view[1, :3] = u
    view[2, :3] = -f
    view[:3, 3] = -view[:3, :3] @ eye
    t = math.tan(math.radians(fov_deg) * 0.5)
    proj = np.zeros((4, 4), dtype=np.float64)
    proj[0, 0] = 1.0 / (aspect * t)
    proj[1, 1] = 1.0 / t
    proj[2, 2] = -(far + near) / (far - near)
    proj[2, 3] = -2.0 * far * near / (far - near)
    proj[3, 2] = -1.0
    return np.ascontiguousarray(proj @ view, dtype=np.float64)


def _make_quad(p0, p1, p2, p3, normal=(0.0, 0.0, 1.0), color=(1.0, 1.0, 1.0, 1.0)):
    pos = np.ascontiguousarray([p0, p1, p2, p3], dtype=np.float64)
    nrm = np.ascontiguousarray([normal] * 4, dtype=np.float64)
    uv = np.ascontiguousarray([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    col = np.ascontiguousarray([color] * 4, dtype=np.float32)
    idx = np.ascontiguousarray([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    return pos, nrm, uv, col, idx


def _make_batch(pos, nrm, uv, col, idx, mat, *, first_id=0, owner_idx=0,
                outline_normal=None, outline_width=None):
    b = render.BatchDesc()
    b.pos = pos.ctypes.data
    b.normal = nrm.ctypes.data
    b.uv = uv.ctypes.data
    b.color = col.ctypes.data
    b.indices = idx.ctypes.data
    b.n_verts = len(pos)
    b.n_tris = len(idx) // 3
    b.first_id = first_id
    b.owner_idx = owner_idx
    b.mirrored = 0
    b.mat = ct.pointer(mat)
    if outline_normal is not None:
        b.outline_normal = outline_normal.ctypes.data
    if outline_width is not None:
        b.outline_width = outline_width.ctypes.data
    return b


def _make_base_params(w, h, mvp, batches, *, out_hdr=None, out_rgb_u8=None,
                      out_depth=None, aov=None, ss=1, do_blend=0):
    p = render.SceneRenderParams()
    p.out_width = w
    p.out_height = h
    p.ss = ss
    p.background[:] = (0.0, 0.0, 0.0)
    p.light[:] = (0.0, 1.0, 0.0)
    p.light_color[:] = (1.0, 1.0, 1.0)
    p.ambient = 0.25
    p.diffuse = 0.75
    p.mvp[:] = mvp.ravel()
    p.batches = batches
    p.num_batches = len(batches)
    p.num_owners = 1
    p.do_blend = do_blend
    p.probe_owner_idx = -1
    if out_hdr is not None:
        p.out_hdr = out_hdr.ctypes.data
    if out_rgb_u8 is not None:
        p.out_rgb_u8 = out_rgb_u8.ctypes.data
    if out_depth is not None:
        p.out_depth = out_depth.ctypes.data
    if aov is not None:
        p.aov = aov.ctypes.data
    return p


class TestCppV2Core(unittest.TestCase):
    def test_abi_struct_sizes_match(self):
        lib = render.get_lib()
        gltf._get_lib()  # skin_layout_matches を検証
        self.assertEqual(lib.light_desc_size(), ct.sizeof(lighting.LightDesc))
        self.assertEqual(lib.reflector_struct_size(), ct.sizeof(reflection.Reflector))
        self.assertEqual(lib.pbr_map_struct_size(), ct.sizeof(ibl.IblMap))
        self.assertEqual(lib.capsule_collider_size(), ct.sizeof(render.CapsuleCollider))
        self.assertEqual(lib.cloth_edge_size(), ct.sizeof(render.ClothEdge))

    def test_skin_outline_normal_and_surface_bind(self):
        lib = gltf._get_lib()
        # 非一様スケール (2, 1, 1) で法線余因子変換を検証
        world = np.diag([2.0, 1.0, 1.0, 1.0]).astype(np.float64)
        rest_pos = np.ascontiguousarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        rest_nrm = np.ascontiguousarray([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        rest_onrm = np.ascontiguousarray([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]], dtype=np.float64)
        out_pos = np.zeros_like(rest_pos)
        out_nrm = np.zeros_like(rest_nrm)
        out_onrm = np.zeros_like(rest_onrm)

        job = gltf._SkinJob()
        job.n_verts = 2
        job.num_joint_sets = 0
        job.has_normal = 1
        job.has_palette = 0
        job.rest_pos = rest_pos.ctypes.data
        job.rest_normal = rest_nrm.ctypes.data
        job.world = world.ctypes.data
        job.out_pos = out_pos.ctypes.data
        job.out_normal = out_nrm.ctypes.data
        job.rest_outline_normal = rest_onrm.ctypes.data
        job.out_outline_normal = out_onrm.ctypes.data
        lib.skin_batch(ct.byref(job), 1)

        # inv(diag(2,1,1))^T * (1,1,0) = (0.5, 1, 0) -> 正規化
        expected = np.array([0.5, 1.0, 0.0]) / math.hypot(0.5, 1.0)
        np.testing.assert_allclose(out_onrm[0], expected, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(out_onrm[1]), 1.0, atol=1e-12)

        # apply_surface_bind 検証
        rlib = render.get_lib()
        src_pos = np.ascontiguousarray(
            [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=np.float64
        )
        src_tris = np.ascontiguousarray([0, 1, 2], dtype=np.uint32)
        binds = (render.SurfaceBind * 2)()
        binds[0] = render.SurfaceBind(tri=0, w0=0.5, w1=0.25, w2=0.25, d=0.015)
        binds[1] = render.SurfaceBind(tri=0, w0=0.0, w1=0.5, w2=0.5, d=-0.02)
        t_pos = np.zeros((2, 3), dtype=np.float64)
        t_nrm = np.zeros((2, 3), dtype=np.float64)
        rlib.apply_surface_bind(
            t_pos.ctypes.data, t_nrm.ctypes.data,
            src_pos.ctypes.data, src_tris.ctypes.data, binds, 2,
        )
        np.testing.assert_allclose(t_pos[0], [0.5, 0.5, 0.015], atol=1e-6)
        np.testing.assert_allclose(t_pos[1], [1.0, 1.0, -0.02], atol=1e-6)
        np.testing.assert_allclose(t_nrm[0], [0.0, 0.0, 1.0], atol=1e-12)

    def test_mtoon_outline_attrs_and_layer_order(self):
        lib = render.get_lib()
        w, h = 64, 64
        mvp = _perspective_mvp([0, 0, 3], [0, 0, 0])

        # 1) MToon mode 4 輪郭線: outline_width=0 vs outline_width=2.5 で面積が変わる
        pos, nrm, uv, col, idx = _make_quad(
            [-0.4, -0.4, 0.0], [0.4, -0.4, 0.0], [0.4, 0.4, 0.0], [-0.4, 0.4, 0.0],
            normal=(0.0, 0.0, 1.0),
        )
        # 頂点ごとの外向き輪郭法線
        onrm = np.ascontiguousarray(
            [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=np.float64
        )
        ow_zero = np.ascontiguousarray([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        ow_wide = np.ascontiguousarray([3.0, 3.0, 3.0, 3.0], dtype=np.float32)

        mat = render.Material()
        mat.mode = 4
        mat.double_sided = 1
        mat.base_factor[:] = (1.0, 1.0, 1.0, 1.0)
        mat.outline_color[:] = (1.0, 0.0, 0.5)
        mat.outline_mix = 0.0
        mat.outline_width = 0.06
        mat.outline_mode = 1
        mat.cutoff = -1.0

        def _render_outline(ow):
            hdr = np.zeros((h, w, 3), dtype=np.float32)
            batches = (render.BatchDesc * 1)(
                _make_batch(pos, nrm, uv, col, idx, mat, outline_normal=onrm, outline_width=ow)
            )
            p = _make_base_params(w, h, mvp, batches, out_hdr=hdr)
            self.assertEqual(lib.render_scene_tiled(ct.byref(p)), 0)
            return hdr

        hdr_zero = _render_outline(ow_zero)
        hdr_wide = _render_outline(ow_wide)
        self.assertGreater((hdr_wide[:, :, 0] > 0.5).sum(), (hdr_zero[:, :, 0] > 0.5).sum())

        # 2) layer_order: 同一深度の半透明2枚が layer_order 順で描画される
        m_red = render.Material()
        m_red.mode = 1
        m_red.double_sided = 1
        m_red.base_factor[:] = (1.0, 0.0, 0.0, 0.9)
        m_red.cutoff = -2.0
        m_red.layer_order = 2  # 手前に来るべき

        m_blue = render.Material()
        m_blue.mode = 1
        m_blue.double_sided = 1
        m_blue.base_factor[:] = (0.0, 0.0, 1.0, 0.9)
        m_blue.cutoff = -2.0
        m_blue.layer_order = 1  # 先に描画

        # バッチ順をわざと red -> blue にしても layer_order で blue -> red の順に描かれる
        batches = (render.BatchDesc * 2)(
            _make_batch(pos, nrm, uv, col, idx, m_red, first_id=0),
            _make_batch(pos, nrm, uv, col, idx, m_blue, first_id=2),
        )
        hdr_layer = np.zeros((h, w, 3), dtype=np.float32)
        p = _make_base_params(w, h, mvp, batches, out_hdr=hdr_layer, do_blend=1)
        self.assertEqual(lib.render_scene_tiled(ct.byref(p)), 0)
        center = hdr_layer[h // 2, w // 2]
        self.assertGreater(center[0], center[2])  # red が上に合成された

    def test_cloth_xpbd_bounded_collision_and_determinism(self):
        lib = render.get_lib()
        # 4頂点ストリップ: v0 ピン留め (w=0)、v1..v3 は重み増加
        skinned = np.ascontiguousarray(
            [[0.0, 1.0, 0.0], [0.0, 0.8, 0.0], [0.0, 0.6, 0.0], [0.0, 0.4, 0.0]],
            dtype=np.float64,
        )
        weights = np.ascontiguousarray([0.0, 0.3, 0.7, 1.0], dtype=np.float32)
        edges = (render.ClothEdge * 3)(
            render.ClothEdge(0, 1, 0.2),
            render.ClothEdge(1, 2, 0.2),
            render.ClothEdge(2, 3, 0.2),
        )
        # 裾の直下にカプセルを置く
        caps = (render.CapsuleCollider * 1)(
            render.CapsuleCollider((0.0, 0.25, -0.2), (0.0, 0.25, 0.2), 0.18)
        )

        def _sim():
            pos = skinned.copy()
            vel = np.zeros_like(pos)
            for _ in range(15):
                rc = lib.cloth_xpbd_step(
                    pos.ctypes.data, vel.ctypes.data, skinned.ctypes.data,
                    weights.ctypes.data, edges, 4, 3, caps, 1,
                    1.0 / 30.0, -500.0, 0.05, 1e-4, 0.1, 0.08, 8,
                )
                self.assertEqual(rc, 0)
            return pos, vel

        pos1, vel1 = _sim()
        pos2, vel2 = _sim()
        # 100% 決定論ビット一致
        np.testing.assert_array_equal(pos1, pos2)
        np.testing.assert_array_equal(vel1, vel2)
        self.assertTrue(np.isfinite(pos1).all())
        # ピン留め頂点は不動
        np.testing.assert_array_equal(pos1[0], skinned[0])
        # 最大逸脱クランプを絶対に超えない
        for i in range(4):
            dev = float(np.linalg.norm(pos1[i] - skinned[i]))
            self.assertLessEqual(dev, 0.08 * float(weights[i]) + 1e-9)

    def test_post_dof_ex_polygonal_and_determinism(self):
        lib = render.get_lib()
        w, h = 64, 64
        # 背景に1点ハイライト（ボケ検証用）+ 左半分は合焦
        base_hdr = np.zeros((h, w, 3), dtype=np.float32)
        base_hdr[h // 2, 48, :] = 10.0  # 背景側の点光源
        base_hdr[h // 2, 12, :] = 2.0   # 合焦側の点
        depth = np.full((h, w), 0.5, dtype=np.float32)  # 左は合焦 (focus=0.5)
        depth[:, 32:] = 0.95  # 右は遠景ボケ

        hdr_round = base_hdr.copy()
        hdr_poly1 = base_hdr.copy()
        hdr_poly2 = base_hdr.copy()

        self.assertEqual(
            lib.post_dof_ex(hdr_round.ctypes.data, depth.ctypes.data, w, h, 40.0, 0.5, 14.0, 64, 7, 0.0), 0
        )
        self.assertEqual(
            lib.post_dof_ex(hdr_poly1.ctypes.data, depth.ctypes.data, w, h, 40.0, 0.5, 14.0, 64, 7, 1.0), 0
        )
        self.assertEqual(
            lib.post_dof_ex(hdr_poly2.ctypes.data, depth.ctypes.data, w, h, 40.0, 0.5, 14.0, 64, 7, 1.0), 0
        )

        # 決定論
        np.testing.assert_array_equal(hdr_poly1, hdr_poly2)
        # 合焦タイル（左端）は変化しない
        np.testing.assert_allclose(hdr_poly1[h // 2, 12], base_hdr[h // 2, 12], atol=1e-6)
        # 背景ハイライトが広がり、かつ 7角形絞り(bladeness=1) と丸ボケ(bladeness=0) で差が出る
        self.assertGreater((hdr_poly1[:, 36:, 0] > 0.01).sum(), 10)
        self.assertGreater(float(np.abs(hdr_poly1 - hdr_round).max()), 1e-4)

    def test_ellipse_4layer_puddle_and_ripples(self):
        lib = render.get_lib()
        w, h = 64, 64
        # 床 (y=0, +Y 向き CCW) と両カメラの上空を覆う明るい赤い天井カード (y=4.0)
        floor_pos, floor_nrm, floor_uv, floor_col, floor_idx = _make_quad(
            [-3.0, 0.0, 3.0], [3.0, 0.0, 3.0], [3.0, 0.0, -3.0], [-3.0, 0.0, -3.0],
            normal=(0.0, 1.0, 0.0),
        )
        ceil_pos, ceil_nrm, ceil_uv, ceil_col, ceil_idx = _make_quad(
            [-25.0, 4.0, -25.0], [25.0, 4.0, -25.0], [25.0, 4.0, 25.0], [-25.0, 4.0, 25.0],
            normal=(0.0, -1.0, 0.0),
        )
        m_floor = render.Material()
        m_floor.mode = 1  # unlit で素地の明度を厳密検証
        m_floor.double_sided = 1
        m_floor.base_factor[:] = (0.4, 0.4, 0.4, 1.0)
        m_floor.cutoff = -1.0

        m_ceil = render.Material()
        m_ceil.mode = 1
        m_ceil.double_sided = 1
        m_ceil.base_factor[:] = (4.0, 0.2, 0.2, 1.0)
        m_ceil.cutoff = -1.0

        def _render_puddle(eye, with_ripple=False):
            mvp = _perspective_mvp(eye, [0.0, 0.0, 0.0], fov_deg=55.0)
            batches = (render.BatchDesc * 2)(
                _make_batch(floor_pos, floor_nrm, floor_uv, floor_col, floor_idx, m_floor, first_id=0),
                _make_batch(ceil_pos, ceil_nrm, ceil_uv, ceil_col, ceil_idx, m_ceil, first_id=2),
            )
            hdr = np.zeros((h, w, 3), dtype=np.float32)
            p = _make_base_params(w, h, mvp, batches, out_hdr=hdr)
            spec = {
                "position": [0.0, 0.0, 0.0],
                "normal": [0.0, 1.0, 0.0],
                "size": [1.6, 1.6],
                "reflectivity": 0.04,
                "roughness": 0.15,
                "wetness": 1.0,
                "shape": "ellipse",
                "feather": 0.15,
                "dampWidth": 0.35,
                "f0": 0.02,
                "rippleEvents": (
                    [{"u": 0.0, "v": 0.0, "t0": 0.0, "amplitude": 0.25, "speed": 0.6, "wavelength": 0.15, "decay": 0.5}]
                    if with_ripple else []
                ),
            }
            refs, _keep = reflection.render_reflections(lib, p, [spec], mvp, None, None, None, 0.4)
            p.reflectors = ct.addressof(refs)
            p.num_reflectors = 1
            self.assertEqual(lib.render_scene_tiled(ct.byref(p)), 0)
            return hdr

        hdr_low = _render_puddle([0.0, 0.6, 2.6])
        hdr_top = _render_puddle([0.0, 2.8, 0.2])
        hdr_rip = _render_puddle([0.0, 0.6, 2.6], with_ripple=True)

        # 水たまり中心では赤い天井が映り込む
        self.assertGreater(float(hdr_low[h // 2, w // 2, 0]), 0.45)
        # ローアングルの方が真上俯瞰よりフレネル反射が強い (F0=0.02)
        self.assertGreater(float(hdr_low[h // 2, w // 2, 0]), float(hdr_top[h // 2, w // 2, 0]))
        # 端の dry 領域は元の素地 0.4 のまま
        self.assertAlmostEqual(float(hdr_top[2, 2, 0]), 0.4, places=3)
        # damp 帯では素地 0.4 より暗化しつつ反射（R > G の赤み）はゼロ
        damp_pixels = hdr_top[(hdr_top[:, :, 0] < 0.38) & (hdr_top[:, :, 0] > 0.20) & (np.abs(hdr_top[:, :, 0] - hdr_top[:, :, 1]) < 1e-4)]
        self.assertGreater(len(damp_pixels), 0)
        # リップルイベントが反射像を変化させる
        self.assertGreater(float(np.abs(hdr_rip - hdr_low).max()), 1e-3)

    def test_area_light_pbr_and_mtoon(self):
        lib = render.get_lib()
        w, h = 48, 48
        mvp = _perspective_mvp([0, 1.5, 2.2], [0, 0, 0])
        pos, nrm, uv, col, idx = _make_quad(
            [-1.5, 0.0, 1.5], [1.5, 0.0, 1.5], [1.5, 0.0, -1.5], [-1.5, 0.0, -1.5],
            normal=(0.0, 1.0, 0.0),
        )
        area_spec = {
            "id": "softbox",
            "type": "area",
            "position": [0.0, 1.2, 0.0],
            "target": [0.0, 0.0, 0.0],
            "color": [1.0, 0.9, 0.8],
            "intensity": 6.0,
            "width": 1.2,
            "height": 0.6,
            "range": 10.0,
        }
        descs, _, _ = lighting.pack_lights([area_spec], lambda v: np.eye(3))

        for is_pbr in (True, False):
            mat = render.Material()
            mat.mode = 0 if is_pbr else 3
            mat.pbr = 1 if is_pbr else 0
            mat.double_sided = 1
            mat.base_factor[:] = (0.8, 0.8, 0.8, 1.0)
            mat.shade_factor[:] = (0.2, 0.2, 0.2)
            mat.metallic = 0.0
            mat.roughness = 0.35
            mat.cutoff = -1.0

            batches = (render.BatchDesc * 1)(_make_batch(pos, nrm, uv, col, idx, mat))
            hdr = np.zeros((h, w, 3), dtype=np.float32)
            p = _make_base_params(w, h, mvp, batches, out_hdr=hdr)
            p.ambient = 0.0
            p.diffuse = 0.0
            p.lights = ct.addressof(descs)
            p.num_lights = 1
            if is_pbr:
                lut = ibl.direct_lut()
                p.environment = ct.addressof(lut)
            self.assertEqual(lib.render_scene_tiled(ct.byref(p)), 0)
            center = hdr[h // 2, w // 2]
            self.assertGreater(float(center[0]), 0.05)
            self.assertGreater(float(center[0]), float(center[2]))  # 暖色ライト

    def test_capsule_ao_and_post_gtao(self):
        lib = render.get_lib()
        w, h = 48, 48
        mvp = _perspective_mvp([0, 2.0, 2.0], [0, 0, 0])
        pos, nrm, uv, col, idx = _make_quad(
            [-1.5, 0.0, 1.5], [1.5, 0.0, 1.5], [1.5, 0.0, -1.5], [-1.5, 0.0, -1.5],
            normal=(0.0, 1.0, 0.0),
        )
        caps = (render.CapsuleCollider * 1)(
            render.CapsuleCollider((0.0, 0.15, 0.0), (0.0, 0.6, 0.0), 0.25)
        )

        def _render_ao(ao_receive, use_caps):
            mat = render.Material()
            mat.mode = 0
            mat.double_sided = 1
            mat.base_factor[:] = (1.0, 1.0, 1.0, 1.0)
            mat.cutoff = -1.0
            mat.ao_receive = ao_receive
            batches = (render.BatchDesc * 1)(_make_batch(pos, nrm, uv, col, idx, mat))
            hdr = np.zeros((h, w, 3), dtype=np.float32)
            p = _make_base_params(w, h, mvp, batches, out_hdr=hdr)
            p.ambient = 0.5
            p.diffuse = 0.0
            if use_caps:
                p.ao_capsules = ct.addressof(caps)
                p.num_ao_capsules = 1
                p.ao_strength = 0.9
            self.assertEqual(lib.render_scene_tiled(ct.byref(p)), 0)
            return hdr

        floor_no_ao = _render_ao(1.0, False)
        floor_with_ao = _render_ao(1.0, True)
        face_no_ao = _render_ao(0.0, False)
        face_with_ao = _render_ao(0.0, True)

        # 床 (ao_receive=1.0) はカプセル直下が暗化する
        self.assertLess(float(floor_with_ao[h // 2, w // 2, 0]), float(floor_no_ao[h // 2, w // 2, 0]) * 0.7)
        # 顔 (ao_receive=0.0) は 1 ビットも汚れない
        np.testing.assert_array_equal(face_no_ao, face_with_ao)

        # post_gtao の検証（AovPixel + 凹コーナー）
        aov_dtype = np.dtype([
            ("depth", np.float32),
            ("normal", np.float32, 3),
            ("albedo", np.float32, 3),
            ("batch", np.int32),
        ])
        aov = np.zeros((h, w), dtype=aov_dtype)
        # 床 + 垂直壁の2バッチで AOV を生成
        wall_pos, wall_nrm, wall_uv, wall_col, wall_idx = _make_quad(
            [-1.5, 0.0, -0.2], [1.5, 0.0, -0.2], [1.5, 1.5, -0.2], [-1.5, 1.5, -0.2],
            normal=(0.0, 0.0, 1.0),
        )
        m_set = render.Material()
        m_set.mode = 0
        m_set.double_sided = 1
        m_set.base_factor[:] = (1.0, 1.0, 1.0, 1.0)
        m_set.cutoff = -1.0
        batches = (render.BatchDesc * 2)(
            _make_batch(pos, nrm, uv, col, idx, m_set, first_id=0),
            _make_batch(wall_pos, wall_nrm, wall_uv, wall_col, wall_idx, m_set, first_id=2),
        )
        hdr_gtao1 = np.zeros((h, w, 3), dtype=np.float32)
        p = _make_base_params(w, h, mvp, batches, out_hdr=hdr_gtao1, aov=aov)
        p.ambient = 0.6
        p.diffuse = 0.0
        self.assertEqual(lib.render_scene_tiled(ct.byref(p)), 0)
        hdr_orig = hdr_gtao1.copy()
        hdr_gtao2 = hdr_gtao1.copy()
        inv_mvp = np.ascontiguousarray(np.linalg.inv(mvp), dtype=np.float64)
        recv = np.ascontiguousarray([1.0, 0.0], dtype=np.float32)  # 床=1, 壁=0
        self.assertEqual(
            lib.post_gtao(hdr_gtao1.ctypes.data, aov.ctypes.data, w, h, inv_mvp.ctypes.data, 0.15, 0.6, 0.9, recv.ctypes.data, 2),
            0,
        )
        self.assertEqual(
            lib.post_gtao(hdr_gtao2.ctypes.data, aov.ctypes.data, w, h, inv_mvp.ctypes.data, 0.15, 0.6, 0.9, recv.ctypes.data, 2),
            0,
        )
        np.testing.assert_array_equal(hdr_gtao1, hdr_gtao2)
        # 壁 (batch==2, recv=0) は完全不変、床の隅 (batch==1) は暗化する
        wall_mask = aov["batch"] == 2
        floor_mask = aov["batch"] == 1
        np.testing.assert_array_equal(hdr_gtao1[wall_mask], hdr_orig[wall_mask])
        self.assertLess(float(hdr_gtao1[floor_mask, 0].mean()), float(hdr_orig[floor_mask, 0].mean()))

        # 奇数座標にある細い前景は半解像度の床の影を拾わない。
        yy, xx = np.indices((h, w))
        odd = floor_mask & (xx % 2 == 1) & (yy % 2 == 1)
        self.assertTrue(np.any(hdr_gtao1[odd] < hdr_orig[odd]))
        for field, value in (("normal", (1, 0, 0)), ("depth", 0.5)):
            edge = aov.copy()
            edge[field][odd] = value
            result = hdr_orig.copy()
            self.assertEqual(lib.post_gtao(
                result.ctypes.data, edge.ctypes.data, w, h, inv_mvp.ctypes.data,
                0.15, 0.6, 0.9, recv.ctypes.data, 2,
            ), 0)
            np.testing.assert_array_equal(result[odd], hdr_orig[odd])

    def test_parallax_probe_and_toksvig(self):
        lib = render.get_lib()
        # Toksvig 粗さリフト
        self.assertAlmostEqual(lib.pbr_toksvig_roughness(0.15, 1.0), 0.15, places=6)
        self.assertGreater(lib.pbr_toksvig_roughness(0.15, 0.8), 0.15)

        # ボックス視差補正プローブの反射方向シフト検証
        w, h = 32, 32
        mvp = _perspective_mvp([0, 1.0, 2.5], [0, 0, 0])
        pos, nrm, uv, col, idx = _make_quad(
            [-1.5, 0.0, 1.5], [1.5, 0.0, 1.5], [1.5, 0.0, -1.5], [-1.5, 0.0, -1.5],
            normal=(0.0, 1.0, 0.0),
        )
        # 方向によって色が異なる八面体ミップマップを用意
        sh = np.zeros((9, 3), dtype=np.float32)
        sh[0] = (0.2, 0.2, 0.2)
        mw = 8
        mip = np.zeros((mw + 2, mw + 2, 3), dtype=np.float32)
        for y in range(mw + 2):
            for x in range(mw + 2):
                mip[y, x] = (x / float(mw + 1), y / float(mw + 1), 0.5)
        mips_arr = (ct.c_void_p * 1)(mip.ctypes.data)
        lut = np.ascontiguousarray(ibl.brdf_lut(64), dtype=np.float32)

        def _render_probe(has_box):
            env = ibl.IblMap(
                sh.ctypes.data, mips_arr, mw, 1, lut.ctypes.data, lut.shape[0],
                has_box, (-2.0, 0.0, -2.0), (2.0, 3.0, 2.0), (0.0, 1.5, 0.0),
            )
            mat = render.Material()
            mat.mode = 0
            mat.pbr = 1
            mat.double_sided = 1
            mat.base_factor[:] = (1.0, 1.0, 1.0, 1.0)
            mat.metallic = 1.0
            mat.roughness = 0.05
            mat.cutoff = -1.0
            batches = (render.BatchDesc * 1)(_make_batch(pos, nrm, uv, col, idx, mat))
            hdr = np.zeros((h, w, 3), dtype=np.float32)
            p = _make_base_params(w, h, mvp, batches, out_hdr=hdr)
            p.ambient = 0.0
            p.diffuse = 0.0
            p.environment = ct.addressof(env)
            p.environment_strength = 1.0
            self.assertEqual(lib.render_scene_tiled(ct.byref(p)), 0)
            return hdr

        hdr_inf = _render_probe(0)
        hdr_box = _render_probe(1)
        self.assertGreater(float(np.abs(hdr_box - hdr_inf).max()), 1e-3)

    def test_tile_scissor_exact_crop(self):
        lib = render.get_lib()
        w, h = 64, 64
        mvp = _perspective_mvp([0, 0, 2.5], [0, 0, 0])
        pos, nrm, uv, col, idx = _make_quad(
            [-1.2, -1.2, 0.0], [1.2, -1.2, 0.0], [1.2, 1.2, 0.0], [-1.2, 1.2, 0.0],
            normal=(0.0, 0.0, 1.0),
        )
        mat = render.Material()
        mat.mode = 1
        mat.double_sided = 1
        mat.base_factor[:] = (0.2, 0.7, 0.9, 1.0)
        mat.cutoff = -1.0
        batches = (render.BatchDesc * 1)(_make_batch(pos, nrm, uv, col, idx, mat))

        full_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        full_hdr = np.zeros((h, w, 3), dtype=np.float32)
        p_full = _make_base_params(w, h, mvp, batches, out_hdr=full_hdr, out_rgb_u8=full_rgb, ss=2)
        self.assertEqual(lib.render_scene_tiled(ct.byref(p_full)), 0)

        sc_rgb = np.full((h, w, 3), 77, dtype=np.uint8)
        sc_hdr = np.full((h, w, 3), -9.0, dtype=np.float32)
        p_sc = _make_base_params(w, h, mvp, batches, out_hdr=sc_hdr, out_rgb_u8=sc_rgb, ss=2)
        x0, y0, x1, y1 = 10, 12, 50, 44
        p_sc.scissor[:] = (x0, y0, x1, y1)
        self.assertEqual(lib.render_scene_tiled(ct.byref(p_sc)), 0)

        # シザー内部はフル画面描画とビット完全一致
        np.testing.assert_array_equal(sc_rgb[y0:y1, x0:x1], full_rgb[y0:y1, x0:x1])
        np.testing.assert_array_equal(sc_hdr[y0:y1, x0:x1], full_hdr[y0:y1, x0:x1])
        # シザー外部は初期センチネル値のまま不変
        self.assertTrue((sc_rgb[:y0, :, :] == 77).all())
        self.assertTrue((sc_rgb[y1:, :, :] == 77).all())
        self.assertTrue((sc_rgb[:, :x0, :] == 77).all())
        self.assertTrue((sc_rgb[:, x1:, :] == 77).all())
        self.assertTrue((sc_hdr[:y0, :, :] == -9.0).all())
        self.assertTrue((sc_hdr[:, :x0, :] == -9.0).all())


if __name__ == "__main__":
    unittest.main()
