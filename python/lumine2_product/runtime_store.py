"""Provision the pinned upstream Triton for Windows wheel when it is needed."""

from ntpath import isreserved
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
from stat import S_ISLNK
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZipFile

from .model_store import _cache_lock, _cache_root, _check_cancelled, _digest, _fetch


class Wheel:
    record = 'triton_windows-3.5.1.post22.dist-info/RECORD'
    record_digest = 'beaba98fec4873b05ada6154bd70c0fda668d53bd1c396488b1a7178782e4f9b'
    filename = 'triton_windows-3.5.1.post22-cp313-cp313-win_amd64.whl'
    url = ('https://files.pythonhosted.org/packages/f4/5c/'
           'd9bfed41ee7f545e1204c6e2c0d8179d1fa206fcfe837ccbee64f8439405/' + filename)
    size = 46464270
    sha256 = '8c6dec40821afc7f83fa9f5cffbd66a3b380f4cdc1507b9dc360de1c29fa470e'


GPU_FILES = (
    'Assets/Native/cublasLt64_13.dll',
    'Runtime/Packages/torch/lib/cublasLt64_13.dll',
    'Runtime/Packages/torch/lib/cufft64_12.dll',
    'Runtime/Packages/torch/lib/torch_cuda.dll',
)
GPU_ARCHIVE = 'Lumine2-SPX-Edition-v0.1.0-Windows-GPU-Runtime.zip'
GPU_MANIFEST = 'gpu-runtime-download.json'
GPU_URL = 'https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/v0.1.0/' + GPU_ARCHIVE


def _install_gpu_files(root, partial, files, cancelled):
    with ZipFile(partial) as archive:
        expected = {f'Lumine 2 SPX Edition/{path}' for path in GPU_FILES}
        if len(archive.namelist()) != len(expected) or set(archive.namelist()) != expected:
            raise ValueError('GPU 运行组件文件清单与发行版不符')
        for name in GPU_FILES:
            target = root/name
            member = f'Lumine 2 SPX Edition/{name}'
            expected_size, expected_digest = files[name]['size'], files[name]['sha256']
            if archive.getinfo(member).file_size != expected_size:
                raise ValueError('GPU 运行组件文件大小与发行版不符')
            if target.is_file() and target.stat().st_size == expected_size and _digest(target,cancelled) == expected_digest:
                continue
            staged = target.with_name(f'{target.name}.{os.getpid()}.part')
            digest = sha256()
            try:
                with archive.open(member) as source, staged.open('wb') as output:
                    while chunk := source.read(4 << 20):
                        _check_cancelled(cancelled)
                        digest.update(chunk)
                        output.write(chunk)
                if digest.hexdigest() != expected_digest:
                    raise ValueError('GPU 运行组件文件校验失败')
                staged.replace(target)
            finally:
                staged.unlink(missing_ok=True)


def ensure_gpu_runtime(root, status, cancelled, *, verify=False):
    """Install the pinned GPU DLLs bundled in the release's companion archive."""
    from re import fullmatch
    from types import SimpleNamespace

    manifest = root/'Assets'/GPU_MANIFEST
    if not manifest.is_file():
        return
    spec = json.loads(manifest.read_bytes())
    files = spec['files']
    if (set(files) != set(GPU_FILES) or spec['archive'] != GPU_ARCHIVE or
            type(spec['size']) is not int or not 0 < spec['size'] < 2 << 30 or
            not fullmatch(r'[0-9a-f]{64}',spec['sha256']) or
            any(type(item['size']) is not int or not 0 < item['size'] < 2 << 30 or
                not fullmatch(r'[0-9a-f]{64}',item['sha256']) for item in files.values())):
        raise ValueError('GPU 运行组件下载清单无效')

    release = SimpleNamespace(url=GPU_URL,size=spec['size'],sha256=spec['sha256'])
    ready = manifest.with_suffix('.ready')

    def have_files():
        return all((root/name).is_file() and (root/name).stat().st_size == item['size'] for name,item in files.items())

    if not verify and ready.is_file() and ready.read_bytes() == release.sha256.encode('ascii') and have_files():
        return
    cache = _cache_root().parent/'Runtime Dependencies'
    cache.mkdir(parents=True, exist_ok=True)
    partial = cache/(release.sha256[:20]+'.gpu-runtime.part')
    with _cache_lock(partial.with_suffix('.lock'),status,cancelled,label='GPU 运行组件'):
        if not have_files() or any(_digest(root/name,cancelled) != item['sha256'] for name,item in files.items()):
            _fetch(release,partial,status,cancelled,label='GPU 运行组件')
            if _digest(partial,cancelled) != release.sha256:
                partial.unlink()
                raise ValueError('GPU 运行组件校验失败。可重新开始任务以下载完整副本。')
            status('正在准备 GPU 运行组件')
            _install_gpu_files(root,partial,files,cancelled)
        ready.write_text(release.sha256,encoding='ascii')
        partial.unlink(missing_ok=True)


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


def _verified_install(directory, cancelled):
    import base64
    import csv
    record = directory/Wheel.record
    try:
        if _digest(record,cancelled)!=Wheel.record_digest:
            return False
        with record.open(encoding='utf-8',newline='') as rows:
            for name,check,size in csv.reader(rows):
                if name==Wheel.record:
                    continue
                file = directory/name
                if file.is_symlink() or file.stat().st_size != int(size):
                    return False
                digest = base64.urlsafe_b64encode(bytes.fromhex(_digest(file,cancelled)))
                if check != 'sha256='+digest.decode('ascii').rstrip('='):
                    return False
        return True
    except (FileNotFoundError,NotADirectoryError):
        return False


def ensure_triton(root, status, cancelled, *, verify=False):
    destination = _cache_root().parent/'Runtime Dependencies'/Wheel.sha256[:20]
    if _installed(root/'Runtime'/'Packages'):
        return root/'Runtime'/'Packages'
    if not verify and _installed(destination):
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix('.whl.part')
    with _cache_lock(destination.with_suffix('.lock'), status, cancelled, label='运行组件'):
        if _installed(destination) and (not verify or _verified_install(destination,cancelled)):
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
            if not _installed(unpacked) or (verify and not _verified_install(unpacked,cancelled)):
                raise RuntimeError('运行组件不完整')
            _check_cancelled(cancelled)
            if destination.exists():
                destination.replace(destination.with_suffix(f'.damaged-{uuid4().hex[:8]}'))
            unpacked.replace(destination)
        partial.unlink(missing_ok=True)
        return destination
