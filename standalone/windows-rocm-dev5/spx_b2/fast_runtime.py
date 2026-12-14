"""Locations shared by the 0B01.3 picker and the isolated development worker."""
from pathlib import Path
from hashlib import sha256
import os

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
GPU = RESULTS / "dev5-gpu"
NIGHTLY = GPU / "nightly103"
ENV = NIGHTLY / "env"
PYTHON = ENV / "Scripts/python.exe"
WORKER = ROOT / "basicx_dev5/resident/gpu_worker.py"
PLATFORM = ROOT / "upstream/BasicX-SDK-0B01-dev5/files/BasicX-SDK-0B01-dev5/platforms/windows-x86_64"
MODEL = ROOT / "models/mp35b2/Lumine2-SPX-MP3.5b2.spx"
SOURCE = "c18c2237671dc759b1c2be836e9eb6895ef80eecef423721c53bbfb3623ad138"
DLL = GPU / "n103/mixed/profile.dll"
TRUSTED = "483f523905665594bbac2c7a2345b29147c593353ba2dcf0108186f70f3023cf"
REGISTRY = GPU / "n103/registry"
OWNED_DLL = GPU / "owned18/owned.dll"
OWNED = "1fc2e6f4d948328ee423f606d73559c94d7b607aca9219abde44406d135eee1c"
ENGINE = "dev5-hip-graph-10.3"
READER = PLATFORM / "bin/BasicXReader.dll"
SESSION = PLATFORM / "model/BasicXRegisteredSession.dll"
SYSTEM = WORKER.with_name("instant.txt")
MIOPEN = ENV / "Lib/site-packages/_rocm_sdk_devel/share/miopen/db"


def digest(path):
    h = sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def environment():
    env = dict(os.environ, BASICX_DEVELOPER_HOME=str(REGISTRY),
               BASICX_WORKLOAD_LIBRARY=str(READER), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               OMP_NUM_THREADS="6", MIOPEN_SYSTEM_DB_PATH=str(MIOPEN),
               TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL="1", BX_PERF_MODE="mixed",
               MIOPEN_USER_DB_PATH=str(NIGHTLY / "miopen-db"),
               MIOPEN_CUSTOM_CACHE_DIR=str(NIGHTLY / "miopen-cache"),
               BX_GPU_UNITS="251", SPX_DIRECT="38911", SPX_VARIANTS="5")
    for key in ("BX_PERF_TRACE", "BX_GPU_COMPARE", "MIOPEN_FIND_MODE"):
        env.pop(key, None)
    return env
