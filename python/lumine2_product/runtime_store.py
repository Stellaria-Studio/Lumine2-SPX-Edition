"""Provision the pinned upstream Triton for Windows wheel when it is needed."""

from ntpath import isreserved
from pathlib import Path, PurePosixPath
from stat import S_ISLNK
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZipFile

from .model_store import _cache_lock, _cache_root, _check_cancelled, _digest, _fetch


class Wheel:
    filename = 'triton_windows-3.5.1.post22-cp313-cp313-win_amd64.whl'
    url = ('https://files.pythonhosted.org/packages/f4/5c/'
           'd9bfed41ee7f545e1204c6e2c0d8179d1fa206fcfe837ccbee64f8439405/' + filename)
    size = 46464270
    sha256 = '8c6dec40821afc7f83fa9f5cffbd66a3b380f4cdc1507b9dc360de1c29fa470e'


def _installed(directory):
    return ((directory/'triton'/'__init__.py').is_file() and
            (directory/'triton'/'backends'/'nvidia'/'bin'/'ptxas.exe').is_file())


def find_triton(root):
    bundled = root/'Runtime'/'Packages'
    if _installed(bundled):
        return bundled
    destination = _cache_root().parent/'Runtime Dependencies'/Wheel.sha256[:20]
    if not _installed(destination):
        raise FileNotFoundError('Triton 运行组件尚未准备好')
    return destination


def ensure_triton(root, status, cancelled):
    try:
        return find_triton(root)
    except FileNotFoundError:
        destination = _cache_root().parent/'Runtime Dependencies'/Wheel.sha256[:20]
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix('.whl.part')
    with _cache_lock(destination.with_suffix('.lock'), status, cancelled, label='运行组件'):
        if _installed(destination):
            return destination
        _fetch(Wheel, partial, status, cancelled, label='运行组件')
        if _digest(partial, cancelled) != Wheel.sha256:
            partial.unlink()
            raise RuntimeError('运行组件校验失败。请重新开始任务以下载完整副本。')
        status('正在准备运行组件')
        with TemporaryDirectory(prefix='triton-', dir=destination.parent) as stage:
            unpacked = Path(stage)/'wheel'
            unpacked.mkdir()
            with ZipFile(partial) as archive:
                for item in archive.infolist():
                    _check_cancelled(cancelled)
                    path = PurePosixPath(item.filename)
                    if (path.is_absolute() or '\\' in item.filename or ':' in item.filename or
                            any(part == '..' or isreserved(part) for part in path.parts) or
                            S_ISLNK(item.external_attr >> 16)):
                        raise ValueError('运行组件包含无效文件路径')
                    archive.extract(item,unpacked)
            if not _installed(unpacked):
                raise RuntimeError('运行组件不完整')
            _check_cancelled(cancelled)
            if destination.exists():
                destination.replace(destination.with_suffix(f'.damaged-{uuid4().hex[:8]}'))
            unpacked.replace(destination)
        partial.unlink(missing_ok=True)
        return destination
