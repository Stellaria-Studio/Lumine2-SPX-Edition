"""Verify the developer bundle and register in an isolated BasicX directory."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "spx_b2"))
import fast_runtime as rt


def configure():
    sdk = rt.PLATFORM.parents[1]
    for path in [rt.READER, rt.SESSION, rt.WORKER, rt.PYTHON, rt.SYSTEM, sdk / "bin/basicx"]:
        if not path.is_file():
            raise FileNotFoundError(path)
    for path, expected in [(rt.DLL, rt.TRUSTED), (rt.OWNED_DLL, rt.OWNED),
                           (rt.READER, "bf64404d5019282a8ac631ca4c00f8e8399e0723b0296abb24b1dd4f147b687c"),
                           (rt.MODEL, rt.SOURCE)]:
        if rt.digest(path) != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")
        print("Verified", path.name, flush=True)
    rt.REGISTRY.mkdir(parents=True, exist_ok=True)
    for name in ("miopen-db", "miopen-cache"):
        (rt.NIGHTLY / name).mkdir(parents=True, exist_ok=True)
    subprocess.run([rt.PYTHON, "-B", "-X", "utf8", sdk / "bin/basicx", "backend", "register",
                    rt.DLL, "--name", "gpuhip", "--developer", "--gpu",
                    "--local-gpu-sha256", rt.TRUSTED], env=rt.environment(), check=True,
                   stdout=subprocess.DEVNULL)
    if not (rt.REGISTRY / "gpuhip.json").is_file():
        raise RuntimeError("Missing developer registration")
    print("Registered gpuhip for this copy only.")


if __name__ == "__main__":
    configure()
