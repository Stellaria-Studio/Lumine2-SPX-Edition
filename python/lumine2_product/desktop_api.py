"""Public Windows client bindings for BasicX for Lumine 2."""

import ctypes as C
from pathlib import Path


ATTACHING, READY, LOADING, RUNNING, PAUSED, STOPPED, FAILED = range(7)
THINKING_IDLE, THINKING_STREAMING, THINKING_COMPLETE, THINKING_DISCARDED = range(4)


class Options(C.Structure):
    _fields_ = [('size', C.c_uint32), ('temperature', C.c_float), ('top_p', C.c_float),
                ('deadline_ms', C.c_float), ('thinking_ms', C.c_float),
                ('observation_height', C.c_uint32), ('capture_cursor', C.c_uint32)]


class Snapshot(C.Structure):
    _fields_ = [('size', C.c_uint32), ('phase', C.c_uint32), ('ready', C.c_uint32), ('active', C.c_uint32),
                ('status', C.c_char*384), ('action', C.c_char*2048), ('thinking', C.c_char*2048),
                ('action_sequence', C.c_uint32), ('thinking_sequence', C.c_uint32),
                ('context_tokens', C.c_uint32), ('context_capacity', C.c_uint32),
                ('inference_ms', C.c_float), ('input_ms', C.c_float), ('turns', C.c_uint32), ('graph_fallbacks', C.c_uint32),
                ('thinking_state', C.c_uint32), ('thinking_tokens', C.c_uint32), ('thinking_detail', C.c_char*8192)]


def install_root():
    import sys

    return Path(sys.executable).resolve().parent.parent


def verify_window(hwnd, pid):
    import win32con
    import win32gui
    import win32process

    if (not win32gui.IsWindow(hwnd) or not win32gui.IsWindowVisible(hwnd) or
            win32gui.GetAncestor(hwnd, win32con.GA_ROOT) != hwnd or win32process.GetWindowThreadProcessId(hwnd)[1] != pid):
        raise RuntimeError('所选窗口已关闭或发生变化')


def sdk_library(root=None):
    sdk = C.CDLL(str((install_root() if root is None else Path(root))/'BasicXLive.dll'))
    signatures = {
        'open_paired': (C.c_size_t, C.c_wchar_p, C.POINTER(C.c_void_p)),
        'open': (C.c_size_t, C.POINTER(C.c_void_p)),
        'prompt': (C.c_void_p, C.c_char_p, C.c_uint32),
        'set_enabled': (C.c_void_p, C.c_uint32),
        'set_options': (C.c_void_p, C.POINTER(Options)),
        'poll': (C.c_void_p, C.POINTER(Snapshot)),
        'close': (C.c_void_p,),
    }
    for name, args in signatures.items():
        call = getattr(sdk, 'bx_live_' + name)
        call.argtypes = args
        call.restype = None if name == 'close' else C.c_int
    return sdk
