"""Offline host for the actual task adapter. Processes files only, without an actuator."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys
from tempfile import mkdtemp
from time import perf_counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "spx_b2"))
import dev5_engine


def emit(**values):
    print(json.dumps(values, ensure_ascii=False, allow_nan=False), flush=True)


def run(goal, images, rounds):
    logs = ROOT / 'results/logs'
    logs.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(dir=logs))
    print("Worker log", output / "dev5.log", file=sys.stderr, flush=True)
    start = perf_counter()
    times = []
    with dev5_engine.session(output) as worker:
        ready = worker.start(goal)
        emit(**ready, process_to_ready_ms=round((perf_counter()-start)*1000, 3))
        for i in range(rounds * len(images)):
            image = images[i % len(images)]
            tick = perf_counter()
            result = worker.predict(image)
            elapsed = round((perf_counter()-tick)*1000, 3)
            if result["index"] != i or not result["ended"]:
                raise RuntimeError("Incomplete or out-of-order model output")
            emit(**result, request_ms=elapsed, source=i % len(images))
            times.append(elapsed)
    emit(kind="summary", first_request_ms=times[0], subsequent_frames=len(times)-1,
         subsequent_median_ms=median(times[1:]) if len(times)>1 else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--goal", required=True)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("images", type=Path, nargs="+")
    args = p.parse_args()
    if args.rounds < 1:
        p.error("rounds must be positive")
    frames = [cv2.imdecode(np.frombuffer(f.read_bytes(), dtype=np.uint8),
                           cv2.IMREAD_UNCHANGED) for f in args.images]
    run(args.goal, frames, args.rounds)
