"""Explicit desktop qualification through the published BasicX SDK model command."""
import argparse
from dataclasses import dataclass
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

# Only use the reviewed dev5 SDK frontend and matching Windows worker.
MANIFEST_SHA256 = 'f1590f7989d4c081aa7bb4b4b7e5ce1b7df664ea15c5300b9b2825662f267fd5'


def verified_cli(root):
    raw = (root/'service-runtime.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError('请使用完整的 BasicX SDK 0B01-dev5 发行包')
    for name, info in json.loads(raw)['files'].items():
        if name == 'bin/basicx' or name.startswith('platforms/windows-x86_64/'):
            with (root/name).open('rb') as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest() != info['sha256']:
                    raise ValueError('SDK 校验失败 '+name)
    return root/'bin/basicx'


@contextmanager
def _scratch():
    directory = Path(tempfile.mkdtemp(prefix='bx-test-'))
    try:
        yield directory
    finally:
        # NT can defer closing descendant process handles past job retirement.
        until = time.monotonic()+5
        while True:
            try:
                shutil.rmtree(directory)
                break
            except PermissionError:
                if time.monotonic() >= until:
                    raise
                time.sleep(.05)


def _worker(command, directory, cancelled):
    # Hold the CLI at stdin until it belongs to our kill-on-close job. Its
    # registered worker inherits the job even if the desktop closes mid-load.
    import win32api
    import win32job
    from uuid import uuid4
    job = win32job.CreateJobObject(None, 'BasicX-test-'+uuid4().hex)
    level = win32job.JobObjectExtendedLimitInformation
    info = win32job.QueryInformationJobObject(job,level)
    info['BasicLimitInformation']['LimitFlags'] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    win32job.SetInformationJobObject(job,level,info)
    gate = ('import runpy,sys;sys.stdin.buffer.read(1)==b"1" or sys.exit(1);'
            'sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name="__main__")')
    with (directory/'out').open('w+b') as out, (directory/'err').open('w+b') as err:
        proc = subprocess.Popen([command[0],'-I','-X','utf8','-c',gate,*command[1:]],
                                cwd=directory,env=dict(os.environ,TMP=str(directory),TEMP=str(directory)),
                                stdin=subprocess.PIPE,stdout=out,stderr=err,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            handle = win32api.OpenProcess(0x0101, False, proc.pid)  # SET_QUOTA | TERMINATE
            try:
                win32job.AssignProcessToJobObject(job,handle)
            finally:
                handle.Close()
            deadline = time.monotonic()+900
            proc.stdin.write(b'1')
            proc.stdin.close()
            while proc.poll() is None:
                if cancelled.wait(.15):
                    raise InterruptedError('联调已取消')
                if time.monotonic() > deadline:
                    raise TimeoutError('联调超时')
                if any((directory/name).stat().st_size > 16<<20 for name in ('out','err')):
                    raise ValueError('联调输出超过限制')
        finally:
            try:
                # Closing a job is asynchronous. Wait for inherited log handles
                # and the SDK's scratch copy of the module to be released.
                accounting = win32job.JobObjectBasicAccountingInformation
                if win32job.QueryInformationJobObject(job,accounting)['ActiveProcesses']:
                    win32job.TerminateJobObject(job,1)
                    until = time.monotonic()+10
                    while win32job.QueryInformationJobObject(job,accounting)['ActiveProcesses']:
                        if time.monotonic() >= until:
                            break
                        time.sleep(.02)
            finally:
                job.Close()
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
                proc.stdin.close()
        out.seek(0)
        err.seek(max(0,err.seek(0,2)-2048))
        return proc.returncode,out.read((16<<20)+1),err.read().decode('utf-8','replace')


@dataclass(frozen=True)
class BackendTest:
    python: Path
    sdk: Path
    model: Path
    backend: str
    device: str
    trust: tuple
    budget: int
    prompt: str
    context: int
    steps: int

    @classmethod
    def parse(cls, argv):
        parser = argparse.ArgumentParser(prog='Start-Backend-Test.py',allow_abbrev=False)
        parser.add_argument('python',type=Path,help=argparse.SUPPRESS)
        for key in ('sdk','model'):
            parser.add_argument('--'+key,type=Path,required=True)
        parser.add_argument('--backend',required=True)
        parser.add_argument('--device',required=True)
        parser.add_argument('--trust-sha256',required=True,action='append')
        parser.add_argument('--budget-mib',type=int,required=True)
        parser.add_argument('--prompt',default='Observe the frame.')
        parser.add_argument('--context',type=int,default=4096)
        parser.add_argument('--steps',type=int,default=16)
        a = parser.parse_args(argv)
        if not re.fullmatch('[a-zA-Z0-9_-]{1,64}',a.backend) or not re.fullmatch('[a-zA-Z0-9_.:-]{1,96}',a.device):
            raise ValueError('请指定已注册的后端和设备')
        if not all(re.fullmatch('[0-9a-fA-F]{64}',d) for d in a.trust_sha256):
            raise ValueError('请为每个已审查的模块提供完整 SHA-256')
        if not (0<a.budget_mib<=1<<20 and 1<=a.steps<=256 and
                32<=a.context<=131072 and a.context%32==0 and a.prompt.strip()):
            raise ValueError('请检查预算、输出长度、上下文和提示词')
        if not a.model.is_file() or not a.python.is_file():
            raise ValueError('请检查模型文件与 Python 路径')
        verified_cli(a.sdk)
        return cls(a.python.absolute(),a.sdk.resolve(),a.model.resolve(),a.backend,a.device,
                   tuple(d.lower() for d in a.trust_sha256),a.budget_mib,a.prompt,a.context,a.steps)

    def run(self, image, cancelled):
        with _scratch() as directory:
            if isinstance(image,bytes):
                image_path = directory/'frame.png'
                image_path.write_bytes(image)
            else:
                image_path = image.resolve(strict=True)
            args = [str(self.python),str(verified_cli(self.sdk)),'model','run',str(self.model),
                    '--device',self.device,'--backend',self.backend,'--budget-mib',str(self.budget),
                    '--prompt='+self.prompt,'--context',str(self.context),'--steps',str(self.steps),
                    '--image',str(image_path)]
            for digest in self.trust:
                args.extend(['--trust-sha256',digest])
            if cancelled.is_set():
                raise InterruptedError('联调已取消')
            code,raw,error = _worker(args,directory,cancelled)
        if len(raw)>16<<20:
            raise ValueError('联调回执超过限制')
        try:
            row = json.loads(raw)
        except ValueError:
            raise RuntimeError(error.strip() or f'BasicX 未返回有效回执 ({code})') from None
        if code or row.get('status')!='executed':
            raise RuntimeError(row.get('error') or error.strip() or f'BasicX 联调失败 ({code})')
        if (row.get('artifact')!=''.join(self.trust) or row.get('device')!=self.device
                or row.get('input_kind')!='vision_text' or row.get('production_grant') is not False
                or not row.get('calls') or not isinstance(row.get('text'),str)):
            raise ValueError('BasicX 回执与联调请求不匹配')
        return row
