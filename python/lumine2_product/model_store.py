"""Download and verify the portable Lumine 2 model on first use."""

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
from shutil import disk_usage
from stat import S_ISLNK
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen
from uuid import uuid4
from zipfile import BadZipFile, ZipFile


CHUNK = 4 << 20
REQUIRED = frozenset(('spx-weights.json', 'config.json', 'tokenizer.json', 'preprocessor_config.json'))
MANIFEST = 'model-download.json'
READY_FILE = '.model-ready.json'


class ModelDownloadCancelled(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelRelease:
    repo: str
    revision: str
    archive: str
    size: int
    expanded_size: int
    sha256: str

    def __post_init__(self):
        if (not re.fullmatch(r'[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*', self.repo, re.ASCII)
                or not re.fullmatch(r'[A-Za-z0-9][\w.-]{0,79}', self.revision, re.ASCII)
                or not re.fullmatch(r'[A-Za-z0-9][\w.-]*\.zip', self.archive, re.ASCII)
                or not re.fullmatch(r'[0-9a-f]{64}', self.sha256)
                or type(self.size) is not int or not 0 < self.size <= 12 << 30
                or type(self.expanded_size) is not int or not 0 < self.expanded_size <= 16 << 30):
            raise ValueError('模型下载清单无效')

    @property
    def url(self):
        return f'https://huggingface.co/{self.repo}/resolve/{quote(self.revision, safe="")}/{self.archive}?download=true'

    @property
    def directory(self):
        return f'SPX-MP-3.5a-{self.sha256[:20]}'


def _cache_root():
    home = Path(os.environ['LOCALAPPDATA']) if os.environ.get('LOCALAPPDATA') else Path.home()
    return home/'Stellaria'/'Lumine2 SPX Edition'/'Models'


def _load_release(root):
    manifest = root/'Assets'/MANIFEST
    if not manifest.is_file():
        raise FileNotFoundError('模型尚未安装。请使用完整的软件目录或下载当前版本的模型。')
    return ModelRelease(**json.loads(manifest.read_bytes()))


def _model_files(directory):
    return all((directory/name).is_file() for name in REQUIRED)


def _cached(directory, release):
    try:
        ready = json.loads((directory/READY_FILE).read_bytes())
        return (ready.get('archive_sha256') == release.sha256 and _model_files(directory) and
                all((directory/name).stat().st_size == size for name, size in ready['files'].items()))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def find_model(root):
    """Resolve a completed download or a user-provided offline model directory."""
    embedded = root/'Assets'/'Model'
    if _model_files(embedded):
        return embedded
    release = _load_release(root)
    directory = _cache_root()/release.directory
    if not _cached(directory, release):
        raise FileNotFoundError('模型下载还未完成')
    return directory


def _check_cancelled(cancelled):
    if cancelled():
        raise ModelDownloadCancelled('已停止下载。再次开始任务时可继续。')


@contextmanager
def _cache_lock(path, status, cancelled, *, label='模型'):
    if os.name == 'nt':
        from msvcrt import LK_NBLCK, LK_UNLCK, locking

        def lock(file):
            file.seek(0)
            locking(file.fileno(), LK_NBLCK, 1)

        def unlock(file):
            file.seek(0)
            locking(file.fileno(), LK_UNLCK, 1)
    else:
        from fcntl import LOCK_EX, LOCK_NB, LOCK_UN, flock

        def lock(file):
            flock(file, LOCK_EX | LOCK_NB)

        def unlock(file):
            flock(file, LOCK_UN)

    with path.open('a+b') as file:
        while True:
            _check_cancelled(cancelled)
            try:
                lock(file)
                break
            except OSError:
                status(f'另一个会话正在准备{label}')
                sleep(.25)
        try:
            yield
        finally:
            unlock(file)


def _transfer(release, partial, status, cancelled, label):
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > release.size:
        partial.unlink()
        offset = 0
    if offset == release.size:
        return
    headers = {'Accept-Encoding': 'identity', 'User-Agent': 'Lumine2-SPX-Edition'}
    if offset:
        headers['Range'] = f'bytes={offset}-'
    with urlopen(Request(release.url, headers=headers), timeout=12) as response:
        if response.status == 206 and offset:
            if response.headers['Content-Range'] != f'bytes {offset}-{release.size - 1}/{release.size}':
                raise ValueError('下载服务器返回了错误的续传范围')
        elif response.status == 200:
            offset = 0
        else:
            raise ValueError(f'无法识别模型下载响应（HTTP {response.status}）')
        encoding = response.headers.get('Content-Encoding', 'identity').lower()
        length = response.headers.get('Content-Length')
        if encoding != 'identity' or (length is not None and int(length) != release.size - offset):
            raise ValueError('服务器提供的模型大小与发行清单不符')
        with partial.open('ab' if offset else 'wb') as output:
            sent_at = 0.
            while offset < release.size:
                _check_cancelled(cancelled)
                block = response.read(min(CHUNK, release.size - offset))
                if not block:
                    raise OSError('模型下载连接提前关闭')
                output.write(block)
                offset += len(block)
                now = monotonic()
                if now - sent_at >= .25:
                    unit, divisor = ('GB', 1e9) if release.size >= 1e9 else ('MB', 1e6)
                    status(f'正在下载{label} · {offset / divisor:.2f} / {release.size / divisor:.2f} {unit}')
                    sent_at = now
            if response.read(1):
                raise ValueError('模型下载超过发行清单中的大小')


def _fetch(release, partial, status, cancelled, *, label='模型'):
    for attempt in range(3):
        _check_cancelled(cancelled)
        try:
            _transfer(release, partial, status, cancelled, label)
            return
        except HTTPError as problem:
            if problem.code in (401, 403, 404):
                raise RuntimeError(f'{label}下载链接当前不可用（HTTP {problem.code}）') from problem
            if attempt == 2:
                raise RuntimeError(f'{label}下载失败（HTTP {problem.code}）。可结束捕获后重试。') from problem
        except (OSError, HTTPException) as problem:
            if attempt == 2:
                raise RuntimeError(f'{label}下载连接中断。可结束捕获后重试，已下载的数据会保留。') from problem
        status(f'{label}下载连接中断 · 正在续传')
        sleep(.5 * (attempt + 1))


def _digest(path, cancelled):
    digest = sha256()
    with path.open('rb') as stream:
        while block := stream.read(CHUNK):
            _check_cancelled(cancelled)
            digest.update(block)
    return digest.hexdigest()


def _extract(partial, destination, expected, status, cancelled):
    status('正在解包模型')
    with ZipFile(partial) as archive:
        infos = archive.infolist()
        sizes = {info.filename.casefold(): info.file_size for info in infos}
        if (len(sizes) != len(infos) or len(infos) > 2048 or not REQUIRED.issubset(sizes) or
                sum(sizes.values()) != expected or not any(name.endswith('.safetensors') for name in sizes)):
            raise BadZipFile('模型文件清单与发行清单不符')
        for info in infos:
            name = info.filename
            if (not (name in ('LICENSE','NOTICE.txt') or
                     re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*\.(json|jinja|safetensors)', name))
                    or re.match(r'(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])\.', name, re.IGNORECASE)
                    or S_ISLNK(info.external_attr >> 16)):
                raise BadZipFile('模型压缩包含有不支持的文件')
        for info in infos:
            with archive.open(info) as source, (destination/info.filename).open('xb') as target:
                while block := source.read(CHUNK):
                    _check_cancelled(cancelled)
                    target.write(block)
        return {info.filename: info.file_size for info in infos}


def ensure_model(root, status=lambda _message: None, cancelled=lambda: False):
    try:
        return find_model(root)
    except FileNotFoundError:
        release = _load_release(root)
    cache = _cache_root()
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache/release.directory
    with _cache_lock(cache/(release.directory + '.lock'), status, cancelled):
        if _cached(destination, release):
            return destination
        partial = cache/(release.directory + '.zip.part')
        saved = partial.stat().st_size if partial.exists() else 0
        needed = release.expanded_size + max(0, release.size - min(saved, release.size)) + (64 << 20)
        if disk_usage(cache).free < needed:
            raise RuntimeError(f'模型缓存磁盘至少还需要 {needed / 1e9:.1f} GB 可用空间')
        _fetch(release, partial, status, cancelled)
        status('正在校验模型')
        if _digest(partial, cancelled) != release.sha256:
            partial.unlink()
            raise RuntimeError('模型校验失败。请重新开始任务以下载完整副本。')
        with TemporaryDirectory(prefix='lumine-model-', dir=cache) as stage:
            staged = Path(stage)/'Model'
            staged.mkdir()
            files = _extract(partial, staged, release.expanded_size, status, cancelled)
            ready = {'archive_sha256': release.sha256, 'files': files}
            (staged/READY_FILE).write_text(json.dumps(ready), encoding='utf-8')
            _check_cancelled(cancelled)
            if destination.exists():
                destination.replace(cache/(f'{release.directory}.damaged-{uuid4().hex[:8]}'))
            staged.replace(destination)
        partial.unlink(missing_ok=True)
        return destination
