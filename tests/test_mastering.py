"""量子化前のノイズ分布、BS.1770測定、AAC復号後と配信タグを検証する。"""
import hashlib
import json
import subprocess
import tempfile
import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from audio_master import K_FILTERS, RATE, decode, master_project, measure
from mastering import Mastering, audio_context, encoder_args
from render import get_lib


class MasteringTests(unittest.TestCase):
    def encoded(self, hdr, frame=0, dither=2):
        hdr = np.ascontiguousarray(hdr, np.float32)
        rgb = np.empty(hdr.shape,np.uint8)
        h,w,_ = rgb.shape
        get_lib().post_encode(hdr.ctypes.data,rgb.ctypes.data,w,h,dither,7,frame)
        return rgb

    def test_blue_noise_has_low_frequency_suppression_and_reduces_banding(self):
        value = .13
        linear = ((value+.055)/1.055)**2.4
        source = np.full((64,64,3),linear,np.float32)
        rgb = self.encoded(source)[:,:,0].astype(float)
        power = abs(np.fft.fft2(rgb-rgb.mean()))**2
        freq = np.fft.fftfreq(64)*64
        radius = np.hypot(freq[:,None],freq[None,:])
        self.assertLess(power[(radius>0)&(radius<6)].mean(),.2*power[(radius>20)&(radius<30)].mean())
        ramp = np.linspace(.0005,.005,1024)
        hdr = np.broadcast_to(ramp[None,:,None],(128,1024,3)).copy()
        expected = np.where(ramp<=.0031308,12.92*ramp,1.055*ramp**(1/2.4)-.055)*255
        def error(mode):
            raw = self.encoded(hdr,dither=mode)[:,:,0].reshape(16,8,128,8).mean(axis=(1,3))
            truth = expected.reshape(128,8).mean(axis=1)
            return np.mean((raw-truth)**2)
        self.assertLess(error(2),error(0)*.25)

    def test_dither_parallel_and_fades_are_frame_independent(self):
        scene = SimpleNamespace(doc={"mastering":{"fadeInFrames":4,"fadeOutFrames":4}},frames=12,fps=24)
        master=Mastering(scene)
        def frame(i):
            hdr=np.full((64,96,3),.32,np.float32)
            master.apply_hdr(hdr,i)
            return self.encoded(hdr,i)
        serial=[frame(i) for i in range(12)]
        with ThreadPoolExecutor(4) as pool:
            parallel=list(pool.map(frame,range(12)))
        for a,b in zip(serial,parallel):
            np.testing.assert_array_equal(a,b)
        self.assertEqual(int(serial[0].max()),0)
        self.assertEqual(int(serial[-1].max()),0)
        self.assertFalse(np.array_equal(serial[5],serial[6]))

    def test_bs1770_sine_pink_and_relative_gate(self):
        n=RATE*4
        t=np.arange(n)/RATE
        sine=np.repeat((.1*np.sin(2*np.pi*1000*t))[:,None],2,axis=1)
        actual=measure(sine)
        z=np.exp(-2j*np.pi*1000/RATE)
        response=np.prod([sum(b[k]*z**k for k in range(3))/sum(a[k]*z**k for k in range(3)) for b,a in K_FILTERS])
        expected=-.691+10*np.log10(.1**2*abs(response)**2)
        self.assertAlmostEqual(actual['integratedLufs'],expected,delta=.02)
        rng=np.random.default_rng(1770)
        frequencies=np.fft.rfftfreq(n,1/RATE)
        spectrum=(rng.normal(size=len(frequencies))+1j*rng.normal(size=len(frequencies)))/np.sqrt(np.maximum(frequencies,20))
        spectrum[(frequencies<20)|(frequencies>20000)]=0
        pink=np.fft.irfft(spectrum,n)
        pink*=.04/np.sqrt(np.mean(pink**2))
        original=np.fft.rfft(pink)
        z=np.exp(-2j*np.pi*frequencies/RATE)
        h=np.prod([sum(b[k]*z**k for k in range(3))/sum(a[k]*z**k for k in range(3)) for b,a in K_FILTERS],axis=0)
        theoretical=-.691+10*np.log10(2*np.mean(np.fft.irfft(original*h,n)**2))
        value=measure(np.repeat(pink[:,None],2,axis=1))['integratedLufs']
        self.assertAlmostEqual(value,theoretical,delta=.2)
        gated=measure(np.concatenate([sine,np.zeros_like(sine),sine*.001]))
        self.assertAlmostEqual(gated['integratedLufs'],actual['integratedLufs'],delta=.2)
        self.assertIsNone(measure(np.zeros((RATE,2)))['integratedLufs'])

    def test_true_peak_resolves_intersample_peaks(self):
        t=np.arange(RATE)/RATE
        signal=.6*np.sin(2*np.pi*8000*t)
        m=measure(signal)
        self.assertGreater(m['truePeakDb']-m['samplePeakDb'],1.)

    def test_srgb_transfer_is_converted_to_bt709_before_yuv_encoding(self):
        project=SimpleNamespace(doc={"mastering":{}},fps=24)
        arguments=encoder_args(project)
        transfer=arguments[arguments.index("-vf")+1]
        samples=[[0,0,0],[32,32,32],[64,64,64],[128,128,128],[192,192,192],[255,255,255],
                 [128,64,32],[230,100,170],[25,210,80]]
        for values in samples:
            rgb=np.asarray(values,dtype=np.float64)/255
            linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
            rec709=np.where(linear<.018,4.5*linear,1.099*linear**.45-.099)
            luminance=rec709 @ np.array([.2126,.7152,.0722])
            expected=np.array([16+219*luminance,128+224*(rec709[2]-luminance)/(2*(1-.0722)),
                               128+224*(rec709[0]-luminance)/(2*(1-.2126))])
            source=np.broadcast_to(np.array(values,np.uint8),(8,8,3)).copy()
            result=subprocess.run(["ffmpeg","-v","error","-f","rawvideo","-s","8x8","-pix_fmt","rgb24","-i","pipe:0",
                                   "-vf",transfer,"-f","rawvideo","-pix_fmt","yuv444p","pipe:1"],
                                  input=source.tobytes(),capture_output=True,check=True)
            actual=np.frombuffer(result.stdout,np.uint8).reshape(3,8,8)[:,4,4]
            np.testing.assert_allclose(actual,expected,atol=1.5,rtol=0,err_msg=str(values))

    def test_aac_remeasurement_color_tags_bit_exact_mp4_and_peak_priority(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            t=np.arange(RATE*2)/RATE
            signal=.13*np.sin(2*np.pi*1000*t)
            audio=folder/'sine.wav'
            with wave.open(str(audio),'wb') as stream:
                stream.setparams((2,2,RATE,0,'NONE','not compressed'))
                stream.writeframes(np.repeat((signal*32767).astype('<i2')[:,None],2,axis=1).tobytes())
            settings={'fadeInSeconds':.05,'fadeOutSeconds':.1,'tailSeconds':.1}
            scene=SimpleNamespace(doc={'mastering':{'audio':settings},'audio':{'volume':1}},audio=audio,frames=48,fps=24,w=96,h=64)
            scene.audio_args=lambda:[]
            hashes=[]
            for i in range(2):
                output=folder/f'{i}.mp4'
                with audio_context(scene) as (args,report):
                    self.assertAlmostEqual(report['achievedLufs'],-14,delta=.15)
                    self.assertLessEqual(report['achievedTruePeakDb'],-1)
                    frames=np.full((48,64,96,3),96,np.uint8)
                    command=['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','96x64','-r','24','-i','pipe:0',*args,*encoder_args(scene),str(output)]
                    subprocess.run(command,input=frames.tobytes(),check=True)
                hashes.append(hashlib.sha256(output.read_bytes()).hexdigest())
                meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(output)]))['streams']
                video=next(x for x in meta if x['codec_type']=='video')
                self.assertEqual([video[k] for k in ('color_primaries','color_transfer','color_space','color_range')],['bt709','bt709','bt709','tv'])
                decoded=decode(output,duration_seconds=2)
                measured=measure(decoded)
                self.assertAlmostEqual(measured['integratedLufs'],-14,delta=.15)
                self.assertLessEqual(measured['truePeakDb'],-1)
            self.assertEqual(*hashes)
            # 高クレストファクタ音源は線形ゲインをピーク制約に合わせる。
            signal=np.repeat((.005*np.sin(2*np.pi*1000*t))[:,None],2,axis=1)
            signal[RATE,0]=.99
            path=folder/'impulse.wav'
            with wave.open(str(path),'wb') as stream:
                stream.setparams((2,2,RATE,0,'NONE','not compressed'))
                stream.writeframes((signal*32767).astype('<i2').tobytes())
            scene.audio=path
            report=master_project(scene,folder/'peak.m4a',{})
            self.assertTrue(report['peakLimited'])
            self.assertLess(report['achievedLufs'],-14.15)
            self.assertLessEqual(report['achievedTruePeakDb'],-1)

    def test_short_audio_still_respects_true_peak_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            t=np.arange(RATE//5)/RATE
            signal=np.repeat((.99*np.sin(2*np.pi*1000*t))[:,None],2,axis=1)
            path=root/"short.wav"
            with wave.open(str(path),"wb") as stream:
                stream.setparams((2,2,RATE,0,"NONE","not compressed"))
                stream.writeframes((signal*32767).astype("<i2").tobytes())
            project=SimpleNamespace(frames=5,fps=24,audio=path,doc={"audio":{}})
            result=master_project(project,root/"master.m4a",{})
            self.assertIsNone(result["achievedLufs"])
            self.assertLessEqual(result["achievedTruePeakDb"],-1)

    def test_sequence_global_fades_and_audio_only_edit_reuses_frame_cache(self):
        from frame_cache import FrameCache
        from scene import open_project, render
        from test_scene import fixture
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            child=root/"child.json"
            child.write_text(json.dumps(fixture()))
            path=root/"sequence.json"
            doc={"version":1,"sequence":[{"scene":"child.json"},{"scene":"child.json"}],
                 "mastering":{"dither":False,"fadeInFrames":3,"fadeOutFrames":3}}
            path.write_text(json.dumps(doc))
            project=open_project(path)
            serial=[project.frame(i) for i in range(project.frames)]
            self.assertEqual(int(serial[0].max()),0)
            self.assertEqual(int(serial[-1].max()),0)
            self.assertGreater(int(serial[3].max()),0)
            self.assertGreater(int(serial[4].max()),0)
            with ThreadPoolExecutor(4) as pool:
                parallel=list(pool.map(project.frame,range(project.frames)))
            for a,b in zip(serial,parallel):
                np.testing.assert_array_equal(a,b)
            with FrameCache(root/"cache.db",project) as cache:
                for i in range(project.frames):cache.fetch(i)
            doc["mastering"]["audio"]={"targetLufs":-18}
            path.write_text(json.dumps(doc))
            edited=open_project(path)
            with FrameCache(root/"cache.db",edited) as cache:
                for i in range(project.frames):np.testing.assert_array_equal(cache.fetch(i),serial[i])
                self.assertEqual(len(cache.hits),project.frames)
                self.assertFalse(cache.misses)
            # 実際のシーケンス動画の出口でもタグとコマ数を確認する。
            path.write_text(json.dumps({**doc,"mastering":{k:v for k,v in doc["mastering"].items() if k!="audio"}}))
            project=open_project(path)
            render(project,root/"sequence.mp4")
            metadata=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams","-of","json",str(root/"sequence.mp4")]))["streams"][0]
            self.assertEqual(metadata["nb_frames"],"8")
            self.assertEqual(metadata["color_primaries"],"bt709")

    def test_sequence_audio_past_source_end_is_silent_and_partial_tail_is_padded(self):
        from audio_master import program_pcm
        from scene import open_project, render
        from test_scene import fixture
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            samples=.1*np.sin(2*np.pi*1000*np.arange(RATE)/RATE)
            with wave.open(str(root/"short.wav"),"wb") as stream:
                stream.setparams((2,2,RATE,0,"NONE","not compressed"))
                stream.writeframes(np.repeat((samples*32767).astype("<i2")[:,None],2,axis=1).tobytes())
            child=fixture();child["frames"]=96;child["audio"]={"file":"short.wav"}
            (root/"child.json").write_text(json.dumps(child))
            sequence={"version":1,"sequence":[{"scene":"child.json","in":48,"out":72},
                                               {"scene":"child.json","in":12,"out":36}],
                      "mastering":{"audio":{}}}
            path=root/"sequence.json";path.write_text(json.dumps(sequence))
            project=open_project(path)
            pcm=program_pcm(project)
            self.assertEqual(pcm.shape,(RATE*2,2))
            np.testing.assert_array_equal(pcm[:RATE],0)
            self.assertGreater(float(np.abs(pcm[RATE:RATE+RATE//2]).max()),.09)
            np.testing.assert_array_equal(pcm[-RATE//2:],0)
            sequence["sequence"]=sequence["sequence"][:1]
            path.write_text(json.dumps(sequence));project=open_project(path)
            render(project,root/"silent.mp4")
            self.assertLessEqual(float(np.abs(decode(root/"silent.mp4")).max()),1e-12)

    def test_extending_dithered_sequence_invalidates_only_changed_fade_frames(self):
        from frame_cache import FrameCache
        from scene import open_project
        from test_scene import fixture
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/"child.json").write_text(json.dumps(fixture()))
            path=root/"sequence.json"
            doc={"version":1,"sequence":[{"scene":"child.json"}]*2,
                 "mastering":{"fadeOutFrames":3}}
            path.write_text(json.dumps(doc));project=open_project(path)
            with FrameCache(root/"frames.db",project) as cache:
                for frame in range(8):cache.fetch(frame)
            self.assertEqual(int(project.frame(7).max()),0)
            doc["sequence"].append({"scene":"child.json"});path.write_text(json.dumps(doc))
            extended=open_project(path)
            with FrameCache(root/"frames.db",extended) as cache:
                for frame in range(8):
                    np.testing.assert_array_equal(cache.fetch(frame),extended.frame(frame))
                self.assertEqual(cache.hits,list(range(6)))
                self.assertEqual(cache.misses,[6,7])
            self.assertGreater(int(extended.frame(7).max()),0)

    def test_master_dither_false_overrides_post_dither(self):
        from scene import Scene
        from test_scene import fixture
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"scene.json"
            doc=fixture()
            doc["background"]=[.004,.004,.004]
            doc["mastering"]={"dither":False}
            doc["post"]=[{"op":"dither","seed":42}]
            disabled=Scene(path,json.dumps(doc).encode()).frame(0)
            doc["post"]=[]
            plain=Scene(path,json.dumps(doc).encode()).frame(0)
            np.testing.assert_array_equal(disabled,plain)
            doc["mastering"]["dither"]=True
            enabled=Scene(path,json.dumps(doc).encode()).frame(0)
            self.assertFalse(np.array_equal(enabled,plain))

    def test_audio_settings_do_not_change_video_dependencies(self):
        def dependency(spec):
            return Mastering(SimpleNamespace(doc={'mastering':{'audio':spec}},frames=48,fps=24)).dependencies(10)
        self.assertEqual(dependency({'targetLufs':-14}),dependency({'targetLufs':-18,'fadeOutSeconds':.2}))

if __name__=='__main__':
    unittest.main()
