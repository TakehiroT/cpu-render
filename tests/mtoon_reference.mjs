// Pythonの試験と同じメッシュをthree-vrmのWebGLシェーダーで描き、参照PNGを書き出す。
import { createRequire } from 'node:module';
import { readFileSync, writeFileSync } from 'node:fs';
import { resolve, dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { execFileSync } from 'node:child_process';

const tests = dirname(fileURLToPath(import.meta.url));
const require = createRequire(join(resolve(process.argv[2] || '.'), 'package.json'));
const { chromium } = require('playwright-core');
const three = dirname(require.resolve('three'));
const vrm = dirname(require.resolve('@pixiv/three-vrm'));
const browser = await chromium.launch({ executablePath: process.env.HS,
  args: ['--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--in-process-gpu'] });
try {
  const page = await browser.newPage();
  const mesh = JSON.parse(execFileSync('python3', [join(tests,'test_mtoon.py'), '--mesh'], {maxBuffer: 8*1024*1024}));
  const modules = new Map([['/three.js',join(three,'three.module.js')], ['/three.core.js',join(three,'three.core.js')],
    ['/vrm.js',join(vrm,'three-vrm.module.js')] ]);
  await page.route('http://ref.local/**', async route => {
    const path = new URL(route.request().url()).pathname;
    if (modules.has(path)) return route.fulfill({contentType:'text/javascript',body:readFileSync(modules.get(path))});
    if (path !== '/') throw new Error('参照できないモジュール '+path);
    return route.fulfill({contentType:'text/html',body:'<script type="importmap">{"imports":{"three":"/three.js"}}</script><canvas></canvas>'});
  });
  await page.goto('http://ref.local/');
  const png = await page.evaluate(async ({pos,normal}) => {
    const T = await import('three');
    const {MToonMaterial} = await import('/vrm.js');
    const r = new T.WebGLRenderer({canvas:document.querySelector('canvas'),antialias:false,preserveDrawingBuffer:true});
    r.setSize(144,144);
    r.setClearColor(new T.Color(.025,.025,.025));
    const scene = new T.Scene();
    const camera = new T.PerspectiveCamera(45,1,.1,10);
    camera.position.z = 3;
    const g = new T.BufferGeometry();
    g.setAttribute('position',new T.Float32BufferAttribute(pos,3));
    g.setAttribute('normal',new T.Float32BufferAttribute(normal,3));
    const mat = new MToonMaterial();
    mat.color.setRGB(.5,.3,.22);
    mat.shadeColorFactor.setRGB(.05,.08,.13);
    mat.shadingToonyFactor=.7;
    mat.parametricRimColorFactor.setRGB(.07,.22,.35);
    mat.parametricRimFresnelPowerFactor=2;
    mat.parametricRimLiftFactor=.1;
    mat.rimLightingMixFactor=0;
    scene.add(new T.Mesh(g,mat));
    const light = new T.DirectionalLight(0xffffff,.8*Math.PI);
    light.position.set(.5,.4,.75);
    scene.add(light,new T.AmbientLight(0xffffff,.2*Math.PI));
    r.render(scene,camera);
    return r.domElement.toDataURL().split(',')[1];
  },mesh);
  writeFileSync(join(tests,'goldens/mtoon-three-vrm.png'),Buffer.from(png,'base64'));
} finally {
  await browser.close();
}
