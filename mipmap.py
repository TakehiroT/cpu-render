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


class MipCache:
    """同じ画像を材質間で共有し、縮小したレベルだけをベイク先に保存する。"""

    def __init__(self, directory):
        self.directory = directory
        self.entries = {}

    def get(self, pixels, color):
        import hashlib

        from scene_output import staged_outputs

        h, w = pixels.shape[:2]
        key = hashlib.sha256(f"mip1/{w}/{h}/{int(color)}".encode())
        key.update(np.ascontiguousarray(pixels))
        digest = key.hexdigest()
        if digest in self.entries:
            return self.entries[digest]
        path = self.directory / (digest + ".mip")
        if path.is_file():
            data = path.read_bytes()
            body = memoryview(data)[32:]
            checksum = key.copy()
            checksum.update(body)
            if data[:32] != checksum.digest():
                raise ValueError(f"ミップマップのチェックサムが一致しません {path}")
            images = [pixels]
            offset = 0
            while max(w, h) > 1:
                w, h = max(w // 2, 1), max(h // 2, 1)
                images.append(np.frombuffer(body, np.uint8, w*h*4, offset).reshape(h, w, 4))
                offset += w*h*4
            if offset != len(body):
                raise ValueError("ミップマップの長さが不正です")
            descriptors = (Level * len(images))(
                *(Level(im.ctypes.data, im.shape[1], im.shape[0]) for im in images)
            )
        else:
            images, descriptors = levels(pixels, color)
            checksum = key.copy()
            for image in images[1:]:
                checksum.update(image)
            with staged_outputs([path]) as staged, staged[0].open("wb") as stream:
                stream.write(checksum.digest())
                for image in images[1:]:
                    stream.write(image)
        self.entries[digest] = images, descriptors
        return self.entries[digest]
