from __future__ import annotations

from .encoder import Encoder
from .exceptions import *

from comcam.stream.profile import StreamFormat

import numpy as np
from PIL import Image
from io import BytesIO

from typing import Callable
from numpy.typing import NDArray


class JPEGEncoder(Encoder):
    """
    Default JPEG encoder.
    """

    def __init__(self, 
                 encoders : dict[StreamFormat, Callable[[NDArray], bytes]] | None = None,
                 quality: int = 85
                 ):
        
        super().__init__()

        # boundary check for quality
        if not 0 <= quality <= 100:
            raise RuntimeError("Quality for JPEG images must be between 0 and 100.")

        # store quality
        self.quality = quality

        # encoder map
        self._encoders: dict[StreamFormat, Callable[[NDArray], bytes]] = {
            StreamFormat.RGB8: self._rgb8,
            StreamFormat.BGR8: self._bgr8,
            StreamFormat.RGBA8: self._rgba8,
            StreamFormat.BGRA8: self._bgra8,
            StreamFormat.GRAY8: self._gray8,
            StreamFormat.DEPTH16: self._depth16,
        } # default encoder

        if encoders is not None:
            # update encoder with provided one
            self._encoders.update(encoders)

    
    def encodable_formats(self):
        return set(self._encoders)


    def encode(self, data : NDArray, format : StreamFormat):
        
        enc = self._encoders.get(format, None)
        
        if enc is None:
            raise UnsupportedFormatError(
                "JPEGEncoder cannot encode format: %s" % format
                )

        return enc(data) # encode and return

    
    """
    Pre-defined encoders
    """

    def _rgb8(self, data : NDArray) -> bytes:
        
        image = Image.fromarray(
            data.astype(np.uint8),
            mode="RGB"
            )

        buffer = BytesIO()
        image.save(
            buffer, 
            format="JPEG", 
            quality=self.quality
            )

        return buffer.getvalue()


    def _bgr8(self, data : NDArray) -> bytes:
        return self._rgb8(data[..., ::-1])


    def _rgba8(self, data : NDArray) -> bytes:
        return self._rgb8(data[..., :3])


    def _bgra8(self, data : NDArray) -> bytes:
        return self._rgb8(data[..., 2::-1])


    def _gray8(self, data : NDArray) -> bytes:
        
        image = Image.fromarray(
            data.astype(np.uint8), 
            mode="L"
            )

        buffer = BytesIO()
        image.save(
            buffer, 
            format="JPEG", 
            quality=self.quality
            )

        return buffer.getvalue()


    def _depth16(self, data : NDArray) -> bytes:
        # Visualize 16-bit depth (typically 0..4000mm for RealSense D400) as 8-bit grayscale
        depth_u16 = data.astype(np.uint16, copy=False)
        max_val = int(depth_u16.max()) if depth_u16.size else 0
        if max_val > 0:
            norm = np.clip((depth_u16.astype(np.float32) / min(max_val, 4000.0)) * 255.0, 0, 255).astype(np.uint8)
        else:
            norm = np.zeros(depth_u16.shape, dtype=np.uint8)
        return self._gray8(norm)