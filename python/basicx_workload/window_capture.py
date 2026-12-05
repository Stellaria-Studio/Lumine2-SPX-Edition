"""Read the client pixels of one Windows Graphics Capture window."""

import ctypes as C
from ctypes import wintypes as W
from pathlib import Path
from time import perf_counter


class WindowCapture:
    def __init__(self, window, library):
        self.lib = C.WinDLL(str(Path(library).resolve(strict=True)))
        self.lib.basicx_window_capture_error.restype = C.c_char_p
        self.lib.basicx_window_capture_open.argtypes = [C.c_size_t]
        self.lib.basicx_window_capture_open.restype = C.c_void_p
        self.lib.basicx_window_capture_bounds.argtypes = [C.c_void_p, C.POINTER(W.RECT)]
        self.lib.basicx_window_capture_read.argtypes = [C.c_void_p, C.c_void_p, C.c_uint32, C.c_uint32,
                                                       C.c_uint64, C.c_uint32, C.POINTER(C.c_int64)]
        self.lib.basicx_window_capture_close.argtypes = [C.c_void_p]
        self.handle = self.lib.basicx_window_capture_open(window)
        if not self.handle:
            raise RuntimeError(self.error())
        self.pixels = None
        self.last_timestamp = 0

    def error(self):
        return (self.lib.basicx_window_capture_error() or b'Window capture failed').decode('utf-8', 'replace')

    def bounds(self):
        box = W.RECT()
        if not self.handle or not self.lib.basicx_window_capture_bounds(self.handle, C.byref(box)):
            raise RuntimeError('The selected capture window is unavailable or minimized')
        return box.left, box.top, box.right, box.bottom

    def read(self, timeout_ms=500, *, max_age_ms=200):
        import numpy as np

        if (type(timeout_ms) is not int or not 1 <= timeout_ms <= 2000 or
                type(max_age_ms) is not int or not 1 <= max_age_ms <= 2000):
            raise ValueError('Capture timeout and maximum frame age must be between 1 and 2,000 ms')
        started = perf_counter()
        frame_time = C.c_int64()
        remaining = timeout_ms
        while remaining > 0:
            left, top, right, bottom = self.bounds()
            width, height = right-left, bottom-top
            if not 1 <= width <= 8192 or not 1 <= height <= 8192:
                raise RuntimeError('The capture window extent exceeds its staging budget')
            shape = height, width, 4
            if self.pixels is None or self.pixels.shape != shape:
                self.pixels = np.empty(shape, dtype=np.uint8)
            result = self.lib.basicx_window_capture_read(self.handle, self.pixels.ctypes.data, width, height,
                                                         self.pixels.strides[0], remaining, C.byref(frame_time))
            if result < 0:
                raise RuntimeError(self.error())
            now = perf_counter()
            if result == 1 and frame_time.value > self.last_timestamp:
                self.last_timestamp = frame_time.value
                time = frame_time.value/10_000_000
                if now-max_age_ms/1000 <= time <= now+.002:
                    return self.pixels, time
            if result == 0:
                break
            remaining = timeout_ms-int((now-started)*1000)
        raise TimeoutError('No new client frame arrived before the capture deadline')

    def close(self):
        if self.handle:
            if not self.lib.basicx_window_capture_close(self.handle):
                raise RuntimeError('Window capture must close on its original thread')
            self.handle = None
            self.pixels = None

    def sample_timestamp(self, timeout_ms=100):
        """Observe one delivered window frame without mapping a pixel buffer."""
        if type(timeout_ms) is not int or not 1 <= timeout_ms <= 2000:
            raise ValueError('Capture timeout must be between 1 and 2,000 ms')
        if not self.handle:
            raise RuntimeError('The selected capture window is closed')
        sample = self.lib.basicx_window_capture_sample
        sample.argtypes = [C.c_void_p, C.c_uint32, C.POINTER(C.c_int64)]
        timestamp = C.c_int64()
        result = sample(self.handle, timeout_ms, C.byref(timestamp))
        if result < 0:
            raise RuntimeError(self.error())
        if result == 1 and timestamp.value > self.last_timestamp:
            self.last_timestamp = timestamp.value
            return timestamp.value / 10_000_000
        return None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
