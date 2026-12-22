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
    profile: str = "MP3.5a"
    source: str = ""

    def __post_init__(self):
        if (not re.fullmatch(r'[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*', self.repo, re.ASCII)
                or not re.fullmatch(r'[A-Za-z0-9][\w.-]{0,79}', self.revision, re.ASCII)
                or not re.fullmatch(r'[A-Za-z0-9][\w.-]*\.(?:zip|spx)', self.archive, re.ASCII)
                or not re.fullmatch(r'[0-9a-f]{64}', self.sha256)
                or type(self.size) is not int or not 0 < self.size <= 12 << 30
                or type(self.expanded_size) is not int or not 0 < self.expanded_size <= 16 << 30
                or (self.container and self.expanded_size != self.size)):
            raise ValueError('模型下载清单无效')

    @property
    def url(self):
        return f'https://huggingface.co/{self.repo}/resolve/{quote(self.revision, safe="")}/{self.archive}?download=true'

    @property
    def directory(self):
        if self.profile!='MP3.5a':
            return f'SPX-{self.profile}-{self.sha256}'
        return f'SPX-MP-3.5a-{self.sha256[:20]}'

    @property
    def container(self):
        return self.archive.endswith('.spx')

    def model_path(self, directory):
        return directory/'model.spx' if self.container else directory


def _cache_root():
    home = Path(os.environ['LOCALAPPDATA']) if os.environ.get('LOCALAPPDATA') else Path.home()
    return home/'Stellaria'/'Lumine2 SPX Edition'/'Models'


INDEX = 'model.safetensors.index.json'
LABELS = {'Lumine2-MPv3sm120':'MP v3 · SM120', 'Lumine2-MPv3compatible':'MP v3 · Compatible', 'MP3.5b1':'MP3.5b1', 'MP3.5b2':'MP3.5b2', 'official':'官方权重', 'MP3.5a':'MP3.5a · 已发布版本'}
CATALOG = 'basicx.model-download.v2'


@dataclass(frozen=True)
class SourceFile:
    repo: str
    revision: str
    archive: str
    size: int
    sha256: str

    @property
    def url(self):
        return f'https://huggingface.co/{self.repo}/resolve/{self.revision}/{self.archive}?download=true'


@dataclass(frozen=True)
class OfficialRelease:
    files: tuple
    sha256: str
    container = False
    profile = 'official'

    @property
    def size(self):
        return sum(item.size for item in self.files)

    @property
    def directory(self):
        return f'official-{self.sha256}'

    def model_path(self, directory):
        return directory


def _official(repo, revision, files, source):
    if repo!='LumineResearch/Lumine2' or not 1<=len(files)<=128:
        raise ValueError('无效的官方权重来源')
    if not (REQUIRED-{'spx-weights.json'}|{INDEX})<=files.keys() or files[INDEX]['sha256']!=source:
        raise ValueError('缺少官方模型配置或索引')
    entries = []
    for name, data in sorted(files.items()):
        if (not re.fullmatch(r'(?:model-\d{5}-of-\d{5}\.safetensors|model\.safetensors\.index\.json|'
                             r'(?:generation_config|config|processor_config|tokenizer|tokenizer_config|preprocessor_config)\.json|chat_template\.jinja)', name, re.ASCII)
                or not re.fullmatch('[a-f0-9]{64}', data['sha256'])
                or type(data['size']) is not int or not 0<data['size']<=8<<30):
            raise ValueError('无效的官方权重文件')
        entries.append(SourceFile(repo,revision,name,data['size'],data['sha256']))
    identity = sha256(json.dumps(files,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    release = OfficialRelease(tuple(entries),identity)
    if release.size>32<<30 or not any(x.archive.endswith('.safetensors') for x in entries):
        raise ValueError('无效的权重分片')
    return release


def catalog(root):
    path = root/'Assets'/MANIFEST
    if not path.is_file():
        return {}
    return parse_catalog(json.loads(path.read_bytes()))


def parse_catalog(data):
    if 'schema' not in data:
        if data.keys()!={'repo','revision','archive','size','expanded_size','sha256'}:
            raise ValueError('旧版模型清单字段无效')
        return {'MP3.5a':(ModelRelease(**data),{})}
    if data['schema']!=CATALOG or not re.fullmatch('[a-f0-9]{64}',data['source_index_sha256']):
        raise ValueError('无法识别模型目录')
    result = {}
    for key,item in data['profiles'].items():
        if (key not in LABELS or
                not re.fullmatch('[a-f0-9]{40}',item['revision'])):
            raise ValueError('无效的权重版本')
        if key=='MP3.5a':
            release = ModelRelease(**{k:item[k] for k in ('repo','revision','archive','size','expanded_size','sha256')})
            if release.container:
                raise ValueError('Expected the legacy zip archive')
        elif key=='official':
            release = _official(item['repo'],item['revision'],item['files'],data['source_index_sha256'])
        else:
            release = ModelRelease(**{k:item[k] for k in ('repo','revision','archive','size','expanded_size','sha256')},
                                   profile=key,source=data['source_index_sha256'])
            if not release.container:
                raise ValueError('新版本需要已封装的 SPX 权重')
        targets = item['targets']
        download_only = item.get('download_only',False)
        if (not isinstance(targets,dict) or type(download_only) is not bool or
                bool(targets)==download_only or
                any(not re.fullmatch(r'(?:cuda-sm\d{2,3}|metal-m[45])',target) or
                    type(limit) is not int or not 0<limit<=131072 for target,limit in targets.items())):
            raise ValueError('缺少已验证设备的显存需求')
        result[key] = release,targets
    if not result or len({x.sha256 for x,_ in result.values()})!=len(result):
        raise ValueError('多个版本指向相同权重')
    return result


def _selection(root):
    key = sha256(os.fsencode(str(root.resolve()))).hexdigest()[:24]
    return _cache_root()/f'selected-{key}.json'


def _load_release(root):
    options = catalog(root)
    if set(options)=={'MP3.5a'}:
        return options['MP3.5a'][0]
    try:
        choice = json.loads(_selection(root).read_bytes())
        selected = options[choice['profile']][0]
        if selected.sha256==choice['sha256']:
            return selected
    except (OSError,TypeError,KeyError,ValueError):
        pass
    raise FileNotFoundError('请先选择并安装此版本支持的模型。')


def probe_device():
    import platform
    import subprocess
    try:
        def query(args):
            return subprocess.check_output(args,timeout=3,text=True,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)).strip()

        if platform.system()=='Darwin':
            name = query(['sysctl','-n','machdep.cpu.brand_string'])
            match = re.fullmatch(r'Apple M([45])(?: Pro)?',name)
            if match:
                return name,'metal-m'+match[1],int(query(['sysctl','-n','hw.memsize']))>>20
        else:
            lines = query(['nvidia-smi','--query-gpu=name,compute_cap,memory.total',
                           '--format=csv,noheader,nounits']).splitlines()
            if len(lines)==1:
                name,cc,memory = (part.strip() for part in lines[0].split(','))
                return name,'cuda-sm'+cc.replace('.',''),int(memory)
    except (ValueError,OSError,subprocess.SubprocessError):
        pass
    if os.name=='nt':
        # A display adapter can recommend a download. Only a validated runtime
        # target from the probe above is eligible for local CUDA execution.
        try:
            import win32api
            for i in range(32):
                adapter = win32api.EnumDisplayDevices(None,i)
                if adapter.StateFlags & 1 and ('VEN_1002' in adapter.DeviceID.upper() or
                                               'AMD RADEON' in adapter.DeviceString.upper()):
                    return adapter.DeviceString,'amd',0
        except Exception:
            # pywintypes.error also signals the end of the adapter list.
            pass
    return '未识别到可用的本机推理设备','',0


def choices(root, device):
    """Execution eligibility, also used for unattended server startup."""
    return _execution_choices(catalog(root),device)


def _execution_choices(versions, device):
    _,target,capacity = device
    order = ['MP3.5b1','MP3.5b2','official']
    if target!='cuda-sm120':
        order[:2] = reversed(order[:2])
    candidates = ['Lumine2-MPv3sm120','Lumine2-MPv3compatible']
    if target!='cuda-sm120':
        candidates.reverse()
    order[:0] = [k for k in candidates if k in versions]
    if 'MP3.5a' in versions:
        order.append('MP3.5a')
    result = []
    for key in order:
        if key not in versions:
            result.append((key,'尚未发布',False))
            continue
        release,targets = versions[key]
        if target=='amd':
            result.append((key,'AMD推理后端暂不支持',False))
        elif not targets and set(versions)!={'MP3.5a'}:
            result.append((key,'当前运行包仅支持下载',False))
        elif targets and target not in targets:
            result.append((key,'此设备暂无合格方案',False))
        elif targets.get(target,0)>capacity:
            result.append((key,f'至少需要 {targets[target]} MiB',False))
        else:
            result.append((key,f'{release.size/1e9:.2f} GB',True))
    return result


@dataclass(frozen=True)
class DownloadOption:
    key: str
    size: str
    local: bool
    recommended: bool
    detail: str
    folder: Path | None = None
    active: bool = False


def _local_folder(release):
    # This is only a navigation hint. Never substitute it for _cached checks.
    if not isinstance(release,(ModelRelease,OfficialRelease)):
        return None
    folder = _cache_root()/release.directory
    try:
        if (folder.is_dir() and not folder.is_symlink() and
                folder.resolve().parent==_cache_root().resolve() and
                (folder/READY_FILE).is_file() and release.model_path(folder).exists()):
            return folder
    except (OSError,RuntimeError):
        pass
    return None


def download_options(root, device, *, paired=False):
    """Every published file is downloadable, independent of the local backend."""
    versions = catalog(root)
    entries = [(key,note,ok) for key,note,ok in _execution_choices(versions,device)
               if key in versions]
    preferred = next((key for key,_,ok in entries if ok),None)
    if not preferred and device[1] in ('amd','cuda-sm89','metal-m4','metal-m5'):
        preferred = 'Lumine2-MPv3compatible' if 'Lumine2-MPv3compatible' in versions else 'MP3.5b2'
    try:
        selected = _load_release(root)
    except FileNotFoundError:
        selected = None
    options = []
    for key,note,ok in entries:
        release = versions[key][0]
        folder = _local_folder(release)
        if paired:
            detail = '局域网模式只下载到本机。服务器需单独安装模型。'
        elif ok:
            detail = '本机可用。已下载的模型会先校验再复用。'
        elif device[1]=='amd':
            detail = 'AMD推理后端暂不支持。可下载权重或连接已配对的服务器。开发者请使用 Start-Backend-Test.py 联调。'
        else:
            detail = note+'。可下载权重，不会更改当前使用的模型。'
        options.append(DownloadOption(key,f'{versions[key][0].size/1e9:.2f} GB',
                                      ok and not paired,key==preferred,detail,folder,
                                      bool(folder and selected==release)))
    return options


def download_choice(root, key, status, cancelled):
    """Populate the verified model cache without changing the active selection."""
    versions = catalog(root)
    if key not in versions:
        raise ValueError('此模型不在发行清单中')
    return ensure_model(root,status,cancelled,release=versions[key][0])


def install_choice(root, key, device, status, cancelled):
    if not any(k==key and ok for k,_,ok in choices(root,device)):
        raise ValueError('此版本暂不可用')
    release = catalog(root)[key][0]
    path = ensure_model(root,status,cancelled,release=release)
    return _activate(root,key,release,path,cancelled)


def _activate(root,key,release,path,cancelled):
    _check_cancelled(cancelled)
    target = _selection(root)
    temp = target.with_suffix('.'+uuid4().hex)
    try:
        temp.write_text(json.dumps(dict(profile=key,sha256=release.sha256)),encoding='utf-8')
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return path


def _install_official(cache, destination, release, status, cancelled):
    stage = cache/(release.directory+'.partial')
    stage.mkdir(exist_ok=True)
    if stage.is_symlink() or any(x.is_symlink() or not x.is_file() or x.name not in
                                 {READY_FILE,*(item.archive for item in release.files)} for x in stage.iterdir()):
        raise ValueError('官方权重暂存目录包含未知文件')
    remaining = sum(item.size-min(item.size,(stage/item.archive).stat().st_size)
                    if (stage/item.archive).exists() else item.size for item in release.files)
    if disk_usage(cache).free<remaining+(64<<20):
        raise RuntimeError('官方分片下载空间不足')
    for i,item in enumerate(release.files,1):
        _check_cancelled(cancelled)
        path = stage/item.archive
        _fetch(item,path,status,cancelled,label=f'官方权重 {i}/{len(release.files)}')
        status(f'正在校验 {item.archive}')
        if _digest(path,cancelled)!=item.sha256:
            path.unlink()
            raise ValueError(f'文件校验失败 {item.archive}')
    weights = json.loads((stage/INDEX).read_bytes())['weight_map']
    if (not weights or set(weights.values())!={item.archive for item in release.files
                                             if item.archive.endswith('.safetensors')}):
        raise ValueError('分片与官方索引不符')
    (stage/READY_FILE).write_text(json.dumps(dict(archive_sha256=release.sha256)),encoding='utf-8')
    _check_cancelled(cancelled)
    if destination.exists():
        destination.replace(cache/(release.directory+'.damaged-'+uuid4().hex))
    stage.replace(destination)
    return destination


def _model_files(directory):
    return all((directory/name).is_file() for name in REQUIRED)


def _container_library(root):
    libraries = ('Stellaria_BasicX_WorkloadBridge.dll', 'libStellaria_BasicX_WorkloadBridge.dylib',
                 'libStellaria_BasicX_WorkloadBridge.so')
    native = root/'Assets'/'Native'
    return next((native/name for name in libraries if (native/name).is_file()), None)


def _cached(directory, release, root):
    try:
        ready = json.loads((directory/READY_FILE).read_bytes())
        if ready.get('archive_sha256') != release.sha256:
            return False
        if isinstance(release,OfficialRelease):
            expected = {READY_FILE,*(item.archive for item in release.files)}
            if directory.is_symlink() or any(f.is_symlink() or f.name not in expected for f in directory.iterdir()):
                return False
            return all((directory/item.archive).stat().st_size==item.size and
                       _digest(directory/item.archive,lambda:False)==item.sha256 for item in release.files)
        if release.container:
            from basicx_workload.spx_container import SPXContainer

            model = release.model_path(directory)
            if model.stat().st_size != release.size or (release.source and _digest(model,lambda:False)!=release.sha256):
                return False
            with SPXContainer(model, library=_container_library(root)) as opened:
                return (opened.content_root == ready['content_root'] and
                        (not release.source or (ready.get('source')==release.source and
                                               ready.get('profile')==release.profile)))
        return (_model_files(directory) and
                all((directory/name).stat().st_size == size for name, size in ready['files'].items()))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def find_model(root):
    """Resolve a completed download or a user-provided offline model."""
    embedded = root/'Assets'/'Model'
    bundled = embedded.with_suffix('.spx')
    if bundled.is_file() and not (root/'Assets'/MANIFEST).is_file():
        return bundled
    if _model_files(embedded) and not (root/'Assets'/MANIFEST).is_file():
        return embedded
    release = _load_release(root)
    directory = _cache_root()/release.directory
    if not _cached(directory, release, root):
        raise FileNotFoundError('模型下载还未完成')
    return release.model_path(directory)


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


def import_model(root, source, device, status, cancelled, *, paired=False):
    """Use the same catalog, content validation and cache transaction as download."""
    source = Path(source)
    if source.suffix.lower()!='.spx' or not source.is_file():
        raise ValueError('请选择 SPX 文件 / Select an SPX file')
    versions = catalog(root)
    matches = {r.sha256:(k,r) for k,(r,_) in versions.items()
               if isinstance(r,ModelRelease) and r.container and r.size==source.stat().st_size}
    status('正在校验文件 / Verifying file')
    identity = _digest(source,cancelled) if matches else None
    if identity not in matches:
        raise ValueError('模型与发行清单不匹配 / File is not in this release catalog')
    key,release = matches[identity]
    path = ensure_model(root,status,cancelled,release=release,local=source)
    active = not paired and any(k==key and ok for k,_,ok in _execution_choices(versions,device))
    if active:
        _activate(root,key,release,path,cancelled)
    return key,path,active


def ensure_model(root, status=lambda _message: None, cancelled=lambda: False, *, release=None, local=None):
    if release is None:
        try:
            return find_model(root)
        except FileNotFoundError:
            release = _load_release(root)
    cache = _cache_root()
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache/release.directory
    with _cache_lock(cache/(release.directory + '.lock'), status, cancelled):
        if _cached(destination, release, root):
            return release.model_path(destination)
        if isinstance(release,OfficialRelease):
            return _install_official(cache,destination,release,status,cancelled)
        extension = '.spx' if release.container else '.zip'
        partial = cache/(release.directory + extension + '.part')
        if local is not None:
            partial = cache/('import-'+uuid4().hex+'.spx.part')
        saved = partial.stat().st_size if partial.exists() else 0
        unpack_bytes = 0 if release.container else release.expanded_size
        needed = unpack_bytes + max(0, release.size - min(saved, release.size)) + (64 << 20)
        if disk_usage(cache).free < needed:
            raise RuntimeError(f'模型缓存磁盘至少还需要 {needed / 1e9:.1f} GB 可用空间')
        try:
            if local is None:
                _fetch(release, partial, status, cancelled)
            else:
                with local.open('rb') as src, partial.open('xb') as dst:
                    while chunk := src.read(CHUNK):
                        _check_cancelled(cancelled)
                        if dst.tell()+len(chunk)>release.size:
                            raise ValueError('SPX size changed during import')
                        dst.write(chunk)
                        status(f'Import · {dst.tell()*100//release.size}%')
            status('正在校验模型')
            if _digest(partial, cancelled) != release.sha256:
                partial.unlink()
                raise RuntimeError('模型校验失败。请重新开始任务以下载完整副本。')
            with TemporaryDirectory(prefix='lumine-model-', dir=cache) as stage:
                staged = Path(stage)/'Model'
                staged.mkdir()
                ready = {'archive_sha256': release.sha256}
                if release.container:
                    from basicx_workload.spx_model_assets import PackedSPXModel

                    with PackedSPXModel(partial, library=_container_library(root)) as opened:
                        if release.source and (
                                opened.source_manifest.get('source_index_sha256')!=release.source or
                                opened.source_manifest.get('quantization')!=release.profile):
                            raise ValueError('模型来源或量化版本与发行清单不符')
                        if release.source:
                            ready.update(source=release.source,profile=release.profile)
                        ready['content_root'] = opened.container.content_root
                        for name in REQUIRED-{'spx-weights.json'}:
                            opened.model_file(name)
                else:
                    ready['files'] = _extract(partial, staged, release.expanded_size, status, cancelled)
                (staged/READY_FILE).write_text(json.dumps(ready), encoding='utf-8')
                _check_cancelled(cancelled)
                if destination.exists():
                    destination.replace(cache/(f'{release.directory}.damaged-{uuid4().hex[:8]}'))
                staged_model = release.model_path(staged)
                if release.container:
                    partial.replace(staged_model)
                try:
                    staged.replace(destination)
                except OSError:
                    if release.container and staged_model.is_file():
                        staged_model.replace(partial)
                    raise
            partial.unlink(missing_ok=True)
        finally:
            if local is not None:
                partial.unlink(missing_ok=True)
        return release.model_path(destination)
