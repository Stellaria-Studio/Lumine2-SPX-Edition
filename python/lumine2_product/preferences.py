"""Local desktop preferences. No model execution or input injection here."""
import json
import locale
import os
from pathlib import Path
from uuid import uuid4


def location():
    return Path(os.environ.get('LOCALAPPDATA') or Path.home())/'Stellaria'/'Lumine2 SPX Edition'/'desktop.json'


def sampling(record):
    from basicx_workload.live_settings import LiveSettings
    values = record.get('sampling')
    if values is None:
        return LiveSettings(1.,.99,2400.,400.)
    if (not isinstance(values,dict) or
            any(type(values.get(name)) not in (float,int) for name,_ in LiveSettings.fields)):
        raise ValueError('Invalid sampling parameters')
    return LiveSettings(**values)


def defaults():
    language = (locale.getlocale()[0] or '').lower()
    return dict(language='zh' if language.startswith(('zh','chinese')) else 'en',
                pause=10, opacity=235, scale=100, recent=[], profiles={}, setup=False)


def profile_text(text):
    text = text.strip()
    if (len(text.encode('utf-8'))>4096 or '<|' in text or '|>' in text or
            any(ord(c)<32 and c not in '\n\r\t' for c in text)):
        raise ValueError('限 4096 字节普通文本 / Plain text only, 4096 bytes maximum')
    return text


def validate(record):
    if (record['language'] not in ('zh','en') or type(record['setup']) is not bool or
        any(type(record[k]) is not int or not lo<=record[k]<=hi for k,lo,hi in
            [('pause',1,12),('opacity',80,255),('scale',75,175)]) or
        not isinstance(record['recent'],list) or not all(isinstance(v,str) for v in record['recent']) or
        not isinstance(record['profiles'],dict)):
        raise ValueError('Invalid desktop preferences')
    sampling(record)
    for entry in record['profiles'].values():
        profile_text(entry['system'])
        profile_text(entry['keys'])
        profile_text(entry.get('mechanics',''))
    return record


def read():
    try:
        return validate({**defaults(),**json.loads(location().read_bytes())})
    except (ValueError,OSError,TypeError,KeyError,AttributeError,OverflowError):
        return defaults()


def save(record):
    path = location()
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix('.'+uuid4().hex)
    try:
        temp.write_text(json.dumps(validate(record),ensure_ascii=False),encoding='utf8')
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def instructions(process):
    entry = read()['profiles'].get(Path(process).name.casefold())
    if not entry:
        return ''
    return '\n'.join(x for x in (entry['system'],
        'Game mechanics\n'+entry['mechanics'] if entry.get('mechanics') else '',
        'Controls\n'+entry['keys'] if entry['keys'] else '') if x)


def read_txt(path):
    path = Path(path)
    if path.suffix.lower()!='.txt' or path.stat().st_size>4099:
        raise ValueError('UTF-8 TXT · 4096 bytes')
    return profile_text(path.read_text(encoding='utf-8-sig'))


def save_txt(path, text):
    path = Path(path)
    if path.suffix.casefold() != '.txt':
        raise ValueError('UTF-8 TXT')
    path.write_text(profile_text(text).replace('\r\n','\n'),encoding='utf-8')


def probe_details():
    import subprocess
    from .model_store import probe_device
    name, target, memory = probe_device()
    lines = [name, f'{target or "—"}    ·    {memory:,} MiB' if memory else 'LAN']
    if target.startswith('cuda'):
        try:
            out = subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,driver_version',
                '--format=csv,noheader,nounits'],timeout=3,text=True,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            free,driver = out.strip().split(',')
            lines.append(f'{int(free):,} MiB free    ·    Driver {driver.strip()}')
        except (OSError,ValueError,subprocess.SubprocessError):
            pass
    return '\r\n'.join(lines)
