"""色空間とアルファを保ちながら、テクスチャ縮小用のミップ列を作る。"""

import ctypes as ct

import numpy as np
from PIL import Image


class Level(ct.Structure):
    _fields_ = [("pixels",ct.c_void_p),("width",ct.c_int),("height",ct.c_int)]


def levels(pixels, color):
    images=[pixels]
    w,h=pixels.shape[1],pixels.shape[0]
    data=pixels.astype(np.float32)/255
    if color:
        rgb=data[:,:,:3]
        data[:,:,:3]=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
    while max(w,h)>1:
        w,h=max(1,w//2),max(1,h//2)
        data=np.stack([np.asarray(Image.fromarray(data[:,:,c]).resize((w,h),Image.Resampling.BOX))
                       for c in range(4)],axis=-1)
        display=data.copy()
        if color:
            rgb=data[:,:,:3]
            display[:,:,:3]=np.where(rgb<=.0031308,12.92*rgb,1.055*rgb**(1/2.4)-.055)
        images.append(np.ascontiguousarray(np.rint(np.clip(display,0,1)*255),np.uint8))
    descriptors=(Level*len(images))(*(Level(im.ctypes.data,im.shape[1],im.shape[0]) for im in images))
    return images,descriptors
