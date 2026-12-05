// KhronosのGLBをThree.js自身のローダーと物理シェーダーで描画する独立参照。
import { createRequire } from 'node:module';
import { dirname, join, resolve } from 'node:path';
import { readFileSync, writeFileSync } from 'node:fs';
const [model, destination, modules, environment, directIntensity] = process.argv.slice(2);
const require = createRequire(join(resolve(modules), '_reference.cjs'));
const {chromium} = require('playwright-core');
const root = dirname(dirname(require.resolve('three')));
const browser = await chromium.launch({executablePath:process.env.HS,
  args:['--enable-unsafe-swiftshader','--ignore-gpu-blocklist','--in-process-gpu']});
try {
  const page = await browser.newPage();
  await page.route('http://ref.local/**',async route=>{
    const path=new URL(route.request().url()).pathname;
    if(path==='/') return route.fulfill({contentType:'text/html',body:
      '<script type="importmap">{"imports":{"three":"/three/build/three.module.js","three/addons/":"/three/examples/jsm/"}}</script><canvas></canvas>'});
    if(path==='/light.hdr' && environment) return route.fulfill({contentType:'application/octet-stream',body:readFileSync(environment)});
    if(path==='/model.glb') return route.fulfill({contentType:'model/gltf-binary',body:readFileSync(model)});
    if(!path.startsWith('/three/')||!path.endsWith('.js')) throw Error('参照モジュールが不正です '+path);
    return route.fulfill({contentType:'text/javascript',body:readFileSync(join(root,path.slice(7)))});
  });
  await page.goto('http://ref.local/');
  const png=await page.evaluate(async({hasEnv,helmet,intensity})=>{
    const T=await import('three'),{GLTFLoader}=await import('three/addons/loaders/GLTFLoader.js');
    const gltf=await new GLTFLoader().loadAsync('/model.glb');
    const canvas=document.querySelector('canvas');
    const renderer=new T.WebGLRenderer({canvas,antialias:false,preserveDrawingBuffer:true});
    renderer.setSize(512,512);
    renderer.toneMapping=T.NoToneMapping;
    renderer.outputColorSpace=T.SRGBColorSpace;
    const scene=new T.Scene();
    scene.background=new T.Color().setRGB(.012,.018,.028);
    scene.add(gltf.scene);
    const camera=new T.PerspectiveCamera(34,1,.1,100);
    camera.position.set(0,0,helmet?4.2:18);camera.lookAt(0,0,0);
    if(hasEnv){
      const {HDRLoader}=await import('three/addons/loaders/HDRLoader.js');
      const texture=await new HDRLoader().loadAsync('/light.hdr');
      texture.mapping=T.EquirectangularReflectionMapping;
      scene.environment=texture;scene.environmentIntensity=.75;
    }
    const light=new T.DirectionalLight(0xffffff,intensity);
    light.position.set(-.45,.7,1);scene.add(light);
    renderer.render(scene,camera);
    const result=canvas.toDataURL('image/png').split(',')[1];
    scene.overrideMaterial=new T.MeshBasicMaterial({color:0xffffff});
    scene.background=new T.Color(0);
    renderer.render(scene,camera);
    return [result,canvas.toDataURL('image/png').split(',')[1]];
  },{hasEnv:Boolean(environment && environment!=='-'),helmet:model.includes('DamagedHelmet'),intensity:Number(directIntensity??2.2)});
  writeFileSync(destination,Buffer.from(png[0],'base64'));
  writeFileSync(destination+'.mask.png',Buffer.from(png[1],'base64'));
} finally {await browser.close();}
