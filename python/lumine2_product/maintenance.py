"""Desktop package validation. Model data and user preferences live outside this tree."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys

from .desktop_api import install_root


def inspect_files(root, cancelled=lambda: False):
    root = Path(root)
    bad = []
    files = json.loads((root/'recovery.json').read_bytes())
    if not {'Runtime/python.exe','BasicXLive.dll'} <= files.keys():
        raise ValueError('Incomplete 0B02 manifest')
    for name, check in files.items():
        if cancelled():
            raise InterruptedError('Cancelled')
        if ('\\' in name or ':' in name or PurePosixPath(name).is_absolute()
                or '..' in PurePosixPath(name).parts):
            raise ValueError('Invalid component path')
        item = root/name
        try:
            if item.stat().st_size == check['bytes']:
                with item.open('rb') as file:
                    if hashlib.file_digest(file,'sha256').hexdigest() == check['sha256']:
                        continue
        except OSError:
            pass
        bad.append(name)
    return bad


def self_test():
    from . import app, desktop_panels, model_store, runtime_store
    from .desktop_api import sdk_library
    if sys.version_info[:2] != (3,13) or not sys.flags.isolated:
        raise RuntimeError('Expected isolated Python 3.13')
    sdk_library()
    bad = inspect_files(install_root())
    if bad:
        raise RuntimeError('Invalid package: '+', '.join(bad[:8]))


def diagnostics(events, details, metrics):
    return '\n'.join(['Lumine 2 SPX Edition 0B02',sys.version.split()[0],details,metrics,*events])


def describe_failure(message, zh):
    detail = str(message)
    if any(key in detail.lower() for key in ('out of memory','cuda_error_out_of_memory','not enough gpu','显存不足')):
        return ('显存不足。停止捕获，降低游戏纹理质量或使用配对服务器，再重试。' if zh else
                'Out of VRAM. Stop capture, reduce game textures or switch to LAN, then retry.')
    return detail
