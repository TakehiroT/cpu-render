"""本物の小数時刻で描いたHDRの蓄積、ベイク補間、フリッカー動画を検証する。"""
import json
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from animation import slerp
from camera_motion import evaluate, follow
from frame_cache import FrameKeys
from motion_blur import CapturePost, FlickerMeter, flicker_report
from post import PostStack
from render import get_lib
from scene import Scene, open_project
from scene_draw import draw_scene
from test_choreography import write_motion_model
from test_scene import fixture
from test_spring_bone import ribbon_document, scene_document, write_glb

ROOT = Path(__file__).resolve().parents[1]


class MotionBlurTests(unittest.TestCase):
    def test_disabled_matches_normal_and_hdr_is_averaged_before_quantization(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'scene.json'
            doc=fixture()
            normal=Scene(path,json.dumps(doc).encode())
            for off in (False,{'shutter':0,'samples':8}):
                disabled=Scene(path,json.dumps({**doc,'motionBlur':off}).encode())
                self.assertIsNone(disabled.motion_blur)
                for i in range(4):np.testing.assert_array_equal(normal.frame(i),disabled.frame(i))
            doc['motionBlur']={'samples':4,'shutter':1}
            blurred=Scene(path,json.dumps(doc).encode())
            frame=0
            expected=np.zeros((blurred.h,blurred.w,3),np.float32)
            times=blurred.motion_blur.times(frame)
            self.assertEqual(times,[.125,.375,.625,.875])
            poses=[]
            for t in times:
                _,_,light,bg,batches,mvp,subjects=blurred.frame_geometry(t)
                poses.append(batches[0].pos.copy())
                capture=CapturePost(PostStack([],blurred))
                draw_scene(batches,mvp,blurred.w,blurred.h,blurred.samples,bg,light,subjects,post=capture,frame=t)
                expected+=capture.hdr
            self.assertFalse(np.array_equal(poses[0],poses[-1]))
            expected/=4
            encoded=np.empty(expected.shape,np.uint8)
            get_lib().post_encode(expected.ctypes.data,encoded.ctypes.data,blurred.w,blurred.h,0,0,frame)
            np.testing.assert_array_equal(blurred.frame(frame),encoded)
            self.assertFalse(np.array_equal(encoded,normal.frame(frame)))
            self.assertEqual(blurred.motion_blur.times(1),[1.,1.,1.,1.])
            np.testing.assert_array_equal(blurred.frame(1),normal.frame(1))
            keys=FrameKeys(blurred,'test')
            first=keys.key(0)
            self.assertEqual(first,keys.key(0))
            self.assertNotEqual(first,keys.key(1))

    def test_dof_focus_point_uses_depth_sample_time_and_finishing_keeps_output_time(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def track(a,b):
                return {"keys":[{"frame":0,"value":a},{"frame":3,"value":b}]}
            doc=fixture()
            doc["nodes"]={"focus":{"shape":"sphere","scale":[.002,.002,.002],
                                    "translation":track([0,0,.9],[0,0,-2.1])}}
            doc["cameras"]={"front":{"eye":track([0,0,1],[0,0,-2]),
                                        "target":track([0,0,0],[0,0,-3]),"near":.001}}
            doc["shots"]=[{"start":0,"camera":"front","subjects":["focus"]}]
            doc["motionBlur"]={"samples":4,"shutter":.5}
            doc["post"]=[{"op":"dof","focusNode":"focus","focalLengthMm":50,"fStop":1.8,"maxRadius":8}]
            doc["mastering"]={"dither":False,"fadeInFrames":2}
            path=root/"scene.json";path.write_text(json.dumps(doc));scene=Scene(path)
            captured=[];original=PostStack.apply
            def applied(post,lib,hdr,rgb,frame,*args):
                captured.append((frame,post.stages[0]["_focusPoint"].copy()))
                return original(post,lib,hdr,rgb,frame,*args)
            with patch.object(PostStack,"apply",applied):
                rgb=scene.frame(0)
            self.assertEqual(int(rgb.max()),0)
            self.assertEqual(captured[0][0],0)
            np.testing.assert_allclose(captured[0][1],[0,0,.9-.3125],atol=1e-12)
            self.assertGreater(int(scene.frame(1).max()),0)

    def test_baked_choreography_uses_slerp_at_true_subframes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            write_motion_model(root/'actor.glb',1.)
            choreo={'version':1,'sources':{'a':{'file':'actor.glb','animation':'Move'}},'base':[{'source':'a','start':0,'end':24}]}
            (root/'dance.json').write_text(json.dumps(choreo))
            doc={'version':1,'frames':24,'fps':24,'resolution':[64,64],
                 'nodes':{'dancer':{'model':'actor.glb','choreo':'dance.json'}},
                 'cameras':{'front':{'eye':[0,1,2],'target':[0,1,0]}},'shots':[{'start':0,'camera':'front'}],
                 'motionBlur':{'samples':4,'shutter':.5}}
            path=root/'scene.json';path.write_text(json.dumps(doc))
            scene=Scene(path);motion=scene.choreos['dancer'];motion.bake()
            a,b=motion.pose(4),motion.pose(5)
            midpoint=motion.pose(4.5)
            expected=motion.skeleton.blend(a,b,lambda _: .5)
            for key in midpoint:np.testing.assert_allclose(midpoint[key],expected[key],atol=1e-12)
            self.assertGreater(np.linalg.norm(midpoint[1]-a[1]),1e-4)
            self.assertNotEqual(motion.digest(4.5),motion.digest(4))
            scene.prepare_parallel()
            serial=[scene.frame(i) for i in (3,4,5)]
            with ThreadPoolExecutor(3) as pool:
                parallel=list(pool.map(scene.frame,(3,4,5)))
            for a,b in zip(serial,parallel):np.testing.assert_array_equal(a,b)

    def test_spring_subframe_rotation_and_cut_do_not_reset_during_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            write_glb(root/'ribbon.glb',ribbon_document())
            doc=scene_document();doc['motionBlur']={'samples':4,'shutter':.5}
            doc['cameras']['front'].update(targetNode='doll',followRadius=2,shake={'meters':.001,'seed':7})
            path=root/'scene.json';path.write_text(json.dumps(doc))
            scene=Scene(path)
            spring=scene.springs['doll']
            spring.bake(lambda f:scene.spring_sample('doll',f))
            first,second=spring.rotations()[4:6]
            np.testing.assert_allclose(spring.sample(4.5),[slerp(a,b,.5) for a,b in zip(first,second)],atol=1e-12)
            self.assertFalse(np.array_equal(spring.sample(4.5),first))
            scene.prepare_parallel()
            expected=[scene.frame(i) for i in (4,5,11,12,23)]
            with ThreadPoolExecutor(4) as pool:
                parallel=list(pool.map(scene.frame,(4,5,11,12,23)))
            for a,b in zip(expected,parallel):np.testing.assert_array_equal(a,b)
            self.assertEqual(scene.motion_blur.times(11),[11.]*4)
            stamp=spring.path.stat().st_mtime_ns
            spring.sample(4.5)
            self.assertEqual(stamp,spring.path.stat().st_mtime_ns)
            spring.resets=(5,)
            np.testing.assert_array_equal(spring.sample(4.5),first)

    def test_camera_follow_and_shake_interpolate_subframes(self):
        sample=lambda f: np.array([float(f),0.,0.])
        midpoint=follow(3.5,0,10,2,sample)
        np.testing.assert_allclose(midpoint,(follow(3,0,10,2,sample)+follow(4,0,10,2,sample))/2)
        spec={'eye':[0,0,3],'target':[0,0,0],'fov':40,'shake':{'seed':7,'meters':.03}}
        a=evaluate(spec,3,0,10,None,0)['eye'];b=evaluate(spec,4,0,10,None,0)['eye']
        np.testing.assert_allclose(evaluate(spec,3.5,0,10,None,0)['eye'],(a+b)/2)

    def test_high_frequency_flicker_video_and_cut_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);w=h=64
            checker=(np.indices((h,w)).sum(axis=0)%2).astype(np.uint8)
            frames=[]
            for i in range(12):
                rgb=np.repeat(((checker*(200 if i%2 else 50))+20)[:,:,None],3,axis=2)
                frames.append(rgb)
            video=root/'flicker.mp4'
            subprocess.run(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','64x64','-r','24','-i','pipe:0',
                            '-c:v','libx264','-crf','0','-pix_fmt','yuv444p',str(video)],input=np.asarray(frames).tobytes(),check=True)
            result=flicker_report(video,threshold=.08)
            self.assertFalse(result['ok'])
            self.assertGreater(result['maxEdgeResidual'],.08)
            proc=subprocess.run([sys.executable,str(ROOT/'motion_blur.py'),str(video),'--threshold','.08'],capture_output=True,text=True)
            self.assertEqual(proc.returncode,3,proc.stderr)
            meter=FlickerMeter()
            for i in range(6):meter.update(frames[0 if i<3 else 1],i,cut=i==3)
            self.assertTrue(meter.report()['ok'])

    def test_vertical_profile_excerpt_keeps_absolute_motion_and_global_fades(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);doc=fixture();doc['motionBlur']={'samples':4,'shutter':.5}
            doc['profiles']={'shorts':{'resolution':[54,96],'excerpt':[1,4],
                                      'mastering':{'dither':False,'fadeInFrames':1,'fadeOutFrames':1}}}
            path=root/'scene.json';path.write_text(json.dumps(doc))
            project=open_project(path,profile='shorts')
            self.assertEqual((project.w,project.h,project.frames),(54,96,3))
            self.assertEqual(project.locate(1)[2],2)
            frames=[project.frame(i) for i in range(3)]
            self.assertEqual(int(frames[0].max()),0)
            self.assertGreater(int(frames[1].max()),0)
            self.assertEqual(int(frames[-1].max()),0)
            with ThreadPoolExecutor(3) as pool:
                parallel=list(pool.map(project.frame,range(3)))
            for a,b in zip(frames,parallel):np.testing.assert_array_equal(a,b)

    def test_sequence_finishing_uses_global_frame_with_blur(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);doc=fixture();doc['motionBlur']={'samples':4,'shutter':.5}
            (root/'scene.json').write_text(json.dumps(doc))
            sequence={'version':1,'sequence':[{'scene':'scene.json'},{'scene':'scene.json'}],
                      'mastering':{'dither':True,'fadeInFrames':2,'fadeOutFrames':2}}
            path=root/'sequence.json';path.write_text(json.dumps(sequence))
            project=open_project(path)
            serial=[project.frame(i) for i in range(8)]
            self.assertEqual(int(serial[0].max()),0)
            self.assertEqual(int(serial[-1].max()),0)
            self.assertGreater(int(serial[4].max()),0)
            with ThreadPoolExecutor(4) as pool:
                parallel=list(pool.map(project.frame,range(8)))
            for a,b in zip(serial,parallel):np.testing.assert_array_equal(a,b)

if __name__=='__main__':
    unittest.main()
