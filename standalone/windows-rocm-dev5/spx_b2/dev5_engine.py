"""Private stdin/stdout transport for the Windows dev5 HIP process."""
from contextlib import contextmanager, suppress
import json
import struct
import subprocess

import psutil
import fast_runtime as rt
import full_hd


class Worker:
    def __init__(self, proc):
        self.proc = proc

    def poll(self):
        return self.proc.poll()

    def kill(self):
        # The venv launcher can itself be the parent of the GPU-owning Python.
        if self.poll() is not None:
            return
        with suppress(psutil.NoSuchProcess):
            parent = psutil.Process(self.proc.pid)
            for child in reversed(parent.children(recursive=True)):
                with suppress(psutil.NoSuchProcess):
                    child.kill()
        self.proc.kill()

    def read(self, kind):
        data = self.proc.stdout.readline()
        if not data:
            raise RuntimeError("dev5 process closed before " + kind)
        result = json.loads(data)
        if result.get("kind") != kind:
            raise RuntimeError("Unexpected dev5 response")
        return result

    def start(self, objective):
        self.proc.stdin.write((json.dumps(objective) + "\n").encode("ascii"))
        self.proc.stdin.flush()
        return self.read("ready")

    def predict(self, bgra):
        jpeg = full_hd.process_frame(bgra)
        self.proc.stdin.write(struct.pack("<I", len(jpeg)) + jpeg)
        self.proc.stdin.flush()
        return self.read("result")


@contextmanager
def session(output):
    cmd = [rt.PYTHON, "-I", "-B", "-X", "utf8", "-u", rt.WORKER]
    with (output / "dev5.log").open("xb") as err:
        with subprocess.Popen(cmd, env=rt.environment(), cwd=output, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=err,
                              creationflags=subprocess.CREATE_NO_WINDOW) as proc:
            worker = Worker(proc)
            try:
                yield worker
                proc.stdin.close()
                if proc.wait():
                    raise RuntimeError("dev5 worker failed to exit cleanly")
            finally:
                if proc.poll() is None:
                    worker.kill()
