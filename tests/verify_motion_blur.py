"""Sophiaの1080p・8サブフレームを実測し、単独と並列のRGBを照合する。"""
import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from blink import rebase_scene
from motion_blur import flicker_report
from render import save_png
from scene import Scene, render


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'output/phase4/motion-blur')
    parser.add_argument('--video',action='store_true',help='240コマの動画とフリッカー測定も保存する')
    args=parser.parse_args()
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    source=ROOT/'examples/stage.json'
    doc=json.loads(source.read_bytes());rebase_scene(doc,source.parent,out)
    doc['resolution']=[1920,1080];doc['motionBlur']={'samples':8,'shutter':.5}
    path=out/'stage.json';path.write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n')
    scene=Scene(path);scene.prepare_parallel()
    frames=[7,38,80,123,167,208,230]
    scene.frame(38)
    timings=[];expected=[]
    for frame in frames:
        began=time.perf_counter();rgb=scene.frame(frame);timings.append(time.perf_counter()-began)
        expected.append(hashlib.sha256(rgb).hexdigest())
        if frame in (7,80,167):save_png(out/f'blur-{frame}.png',rgb)
    with ThreadPoolExecutor(4) as pool:
        actual=[hashlib.sha256(rgb).hexdigest() for rgb in pool.map(scene.frame,frames)]
    assert expected==actual
    report={'resolution':[1920,1080],'subframes':8,'shutterFrames':.5,'samplesPerSubframe':4,
            'indices':frames,'renderSeconds':timings,'medianSeconds':float(np.median(timings)),
            'scope':'予熱後のモーション評価からHDR蓄積・ポスト・RGB8変換まで。PNG保存と動画圧縮は除く。',
            'serialParallelRgbMatch':True,'rgbSha256':expected}
    if args.video:
        render(scene,out/'sophia8.mp4')
        report['blurFlicker']=flicker_report(out/'sophia8.mp4',cuts=[24,158])
        plain=doc.copy();plain.pop('motionBlur')
        plain_path=out/'plain.json';plain_path.write_text(json.dumps(plain,ensure_ascii=False,indent=2)+'\n')
        normal=Scene(plain_path)
        render(normal,out/'plain.mp4')
        report['unblurredFlicker']=flicker_report(out/'plain.mp4',cuts=[24,158])
    (out/'benchmark.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':
    main()
