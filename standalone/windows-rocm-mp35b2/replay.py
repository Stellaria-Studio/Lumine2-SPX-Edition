"""Run the compact MP3.5b2 worker on local files. No screen capture or input."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import mmap
import os
from pathlib import Path
import re
import struct
import subprocess
from time import perf_counter

import cv2
import numpy as np

from container_b2 import SHA
from convert import LANGUAGE, VISION, EXPECTED, digest
from repack import LAYOUT, BLOCK_BYTES

MARKER = "<__media__>"
LAST = {"output.weight", "blk.31.ffn_gate.weight", "blk.31.ffn_down.weight", "blk.31.ffn_up.weight"}
GAMES = ("starrail", "yuanshen", "genshinimpact", "zenlesszonezero", "endfield",
         "bh3", "wuthering waves", "client-win64-shipping")


def check_idle():
    listing = subprocess.check_output(["tasklist.exe", "/fo", "csv", "/nh"], timeout=10).lower()
    if any(f'"{name}.exe"'.encode() in listing for name in GAMES):
        raise RuntimeError("Close the game before using this offline replay tool")


def check_files(runtime, model):
    manifest = json.loads((model / "conversion.json").read_text(encoding="utf-8"))
    if manifest["model_sha256"] != SHA or manifest["files"] != EXPECTED:
        raise ValueError("Expected the pinned compact MP3.5b2 conversion")
    for name in ("prefix_host.exe", "ggml.dll", "ggml-base.dll", "llama.dll", "mtmd.dll", "ggml-hip.dll"):
        if not (runtime / name).is_file():
            raise FileNotFoundError(runtime / name)
    # Catch accidental selection of a stock HIP plugin before any model load.
    # This is a compatibility check. Only run your own trusted build.
    with (runtime / "ggml-hip.dll").open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as dll:
        if any(dll.find(k) < 0 for k in (b"B2_MAT ", b"SPX_B2_CAPTURE_ROWS")):
            raise ValueError("The selected HIP plugin lacks the packed B2 dispatcher")
    for name, sha in EXPECTED.items():
        if digest(model / name) != sha:
            raise ValueError(f"Corrupt or incompatible model file: {name}")
    entries = manifest["graphs"][LANGUAGE]["entries"]
    return {k: LAYOUT[e["encoding"]][0] for k, e in entries.items()
            if e["kind"] in BLOCK_BYTES and not k.startswith("blk.32.")}


def prepare(frame):
    if (frame is None or frame.dtype != np.uint8 or frame.ndim != 3 or
            frame.shape[:2] != (1080, 1920) or frame.shape[2] not in (3, 4)):
        raise ValueError("Expected a 1920x1080 8-bit color image")
    resized = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_LINEAR)
    if resized.shape[2] == 4:
        resized = cv2.cvtColor(resized, cv2.COLOR_BGRA2BGR)
    ok, jpeg = cv2.imencode(".jpg", resized)
    if not ok or jpeg.nbytes > 4 << 20:
        raise ValueError("Cannot encode a 720p observation")
    return jpeg.tobytes()


def packet(data):
    return struct.pack("<I", len(data)) + data


def request(system, jpeg, reuse):
    if not system.strip() or any(s in system for s in (MARKER, "<|im_start|>", "<|im_end|>")):
        raise ValueError("Provide just the system text, without chat wrappers or image markers")
    prompt = ("<|im_start|>system\n" + system.strip() + "<|im_end|>\n<|im_start|>user\n"
              + MARKER + "<|im_end|>\n<|im_start|>assistant\n<|action_start|>")
    data = (b"1" if reuse else b"0") + prompt.encode("utf-8")
    if len(data) > 65536:
        raise ValueError("Prompt exceeds the worker packet limit")
    return packet(data) + packet(jpeg)


def exchange(proc, data=b""):
    if data:
        proc.stdin.write(data)
        proc.stdin.flush()
    line = proc.stdout.readline(65536)
    if not line or not line.endswith(b"\n"):
        raise RuntimeError("Incomplete worker response. Inspect server.log")
    return json.loads(line)


def verify_dispatch(text, matrices):
    if len(matrices) != 201 or not LAST <= matrices.keys():
        raise ValueError("Expected 201 packed base-network matrices")
    if ("using device ROCm0 (AMD Radeon RX 7800M)" not in text or
            "offloaded 34/34 layers to GPU" not in text or
            set(re.findall(r"mtmd_backends: using (\S+) backend", text)) != {"ROCm0"}):
        raise ValueError("Unexpected GPU placement. Inspect server.log")
    seen = {"gemm": {}, "gemv": {}}
    for name, codec, mode, rows in re.findall(r"B2_MAT (\S+) (\d+) (\w+) (\d+)", text):
        if {"gemm": "887", "gemv": "1"}.get(mode) != rows:
            raise ValueError("Unexpected dispatch shape")
        if matrices.get(name) != int(codec):
            raise ValueError(f"Unexpected codec for {name}")
        seen[mode][name] = int(codec)
    for mode, found in seen.items():
        expected = set(matrices) - (LAST if mode == "gemm" else set())
        if set(found) != expected:
            raise ValueError(f"Incomplete {mode} dispatch")
    return {m: {"count": len(d), "int3": list(d.values()).count(LAYOUT["INT3"][0])}
            for m, d in seen.items()}


def verify_stream(text, entries, frames):
    # Large matrices after the first three blocks are staged into a single slot.
    expected = {name: v["size"] for name, v in entries.items()
                if name.startswith("v.blk.") and int(name.split(".")[2]) >= 3 and v["size"] >= 1 << 20}
    seen = {name: int(size) for name, size in re.findall(r"B2_STREAM stage name=(\S+) bytes=(\d+)", text)}
    if len(expected) != 96 or sum(expected.values()) != 730791936 or seen != expected:
        raise ValueError("Mismatched streamed vision tensors")
    totals = re.findall(r"B2_STREAM free bytes=921684928 copies=(\d+) copied_bytes=(\d+) "
                        r"loaded_bytes=921684928 unique=(\d+)", text)
    if len(totals) != 1 or list(map(int, totals[0])) != [frames * 96, frames * sum(seen.values()), 96]:
        raise ValueError("Unexpected transfer totals")
    return dict(unique=96, copies=frames * 96, bytes=frames * sum(seen.values()))


def run(args):
    check_idle()
    model, runtime, out = (path.resolve() for path in (args.model, args.runtime, args.output))
    system = args.system.read_text(encoding="utf-8-sig")
    matrices = check_files(runtime, model)
    settings = dict(GGML_CUDA_DISABLE_FUSION="1", GGML_CUDA_DISABLE_GRAPHS="1",
                    SPX_B2="1", SPX_B2_CAPTURE_ROWS="887", ROCBLAS_USE_HIPBLASLT="1")
    if args.stream_vision:
        settings.update(SPX_B2_STREAM_VISION="1", SPX_B2_PAUSE_US="2450")
    if args.audit:
        settings.update(SPX_B2_AUDIT=str(out), SPX_B2_AUDIT_EXTENDED="1")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("GGML_", "SPX_B2", "MTMD_", "ROCBLAS_", "HIPBLASLT_"))}
    env.update(settings)
    env["PATH"] = str(runtime) + os.pathsep + env["PATH"]
    cmd = [runtime / "prefix_host.exe", runtime, model / LANGUAGE, model / VISION, "joint"]
    out.mkdir(parents=True, exist_ok=False)
    def save(name, data):
        (out / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                encoding="utf-8")
    save("settings.json", {"environment": settings})
    rows = []
    log = out / "server.log"
    with log.open("xb") as err, ThreadPoolExecutor(1) as pool:
        start = perf_counter()
        with subprocess.Popen(cmd, cwd=runtime, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=err) as proc:
            try:
                hello = pool.submit(exchange, proc).result(timeout=120)
                if hello != {"ready": True, "marker": MARKER}:
                    raise ValueError("Unexpected worker protocol")
                startup = (perf_counter() - start) * 1000
                for i, path in enumerate(args.image):
                    check_idle()
                    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
                    begin = perf_counter()
                    data = request(system, prepare(image), not args.no_cache)
                    sent = perf_counter()
                    row = pool.submit(exchange, proc, data).result(timeout=120)
                    row.update(wall_ms=(perf_counter() - sent) * 1000, prepare_image_ms=(sent - begin) * 1000)
                    expected = row["prefix_tokens"] if i and not args.no_cache else 0
                    if (row["cache_n"] != expected or row["image_tokens"] != 880 or
                            row["image_positions"] != 40 or row["tail_tokens"] != 7 or
                            row["joint_ms"] is None or not 1 <= len(row["tokens"]) <= 56):
                        raise ValueError("Unexpected joint batch, cache or response")
                    row["action_end"] = row["tokens"][-1] == 248078
                    rows.append(row)
                    print(f"Frame {i+1}: {row['wall_ms']:.1f} ms, prefix hit {row['cache_n']}, "
                          f"action end {row['action_end']}", flush=True)
                proc.stdin.close()
                if proc.wait(timeout=15):
                    raise RuntimeError("Worker failed during shutdown")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
    text = log.read_text(encoding="utf-8", errors="replace")
    if text.count("B2_JOINT rows=887 ") != len(rows):
        raise ValueError("Missing joint batch traces")
    dispatch = verify_dispatch(text, matrices)
    results = dict(startup_ms=startup, dispatch=dispatch, frames=rows)
    if args.stream_vision:
        manifest = json.loads((model / "conversion.json").read_text(encoding="utf-8"))
        results["transfers"] = verify_stream(text, manifest["graphs"][VISION]["entries"], len(rows))
    save("results.json", results)
    print("Validated dispatch", dispatch)
    print(out / "results.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", required=True, type=Path, help="Trusted B2 worker and DLL directory")
    parser.add_argument("--model", required=True, type=Path, help="Output of convert.py")
    parser.add_argument("--system", required=True, type=Path, help="UTF-8 system prompt including the objective")
    parser.add_argument("--image", required=True, type=Path, nargs="+", help="Local 1080p images in order")
    parser.add_argument("--output", required=True, type=Path, help="New private directory for results")
    parser.add_argument("--audit", action="store_true", help="Save private activation samples for audit.py")
    parser.add_argument("--no-cache", action="store_true", help="Recompute the system prefix for each image")
    parser.add_argument("--stream-vision", action="store_true", help="Use the optional streaming build")
    run(parser.parse_args())
