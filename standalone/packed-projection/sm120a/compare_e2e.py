# SPDX-License-Identifier: AGPL-3.0-only
"""Compare recorded end-to-end runs of a standalone candidate and an SDK.

Collection is separate from evaluation. A receipt cannot certify that a
runner was independent or that the corresponding source was reviewed.
"""

import argparse
import json
import math
import re
import statistics
from pathlib import Path


SCHEMA = "stellaria.spx-community-e2e.v1"
DIGEST = re.compile(r"[0-9a-f]{64}")


def positive_number(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def summarize(receipt, label, warm_min):
    if receipt.get("schema") != SCHEMA or receipt.get("runner") != label:
        raise ValueError(f"unexpected {label} receipt schema or runner")
    ids = (receipt.get("build_sha256"), receipt.get("model_sha256"))
    if any(not isinstance(v, str) or DIGEST.fullmatch(v) is None for v in ids):
        raise ValueError(f"invalid {label} build or weight identity")
    device = receipt.get("device")
    if not isinstance(device, str) or not device.strip():
        raise ValueError("must name the exact GPU/driver environment")
    samples = receipt.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError(f"{label} has no runs")
    groups = {}
    for sample in samples:
        frame = sample.get("request_sha256")
        if not isinstance(frame, str) or DIGEST.fullmatch(frame) is None:
            raise ValueError("invalid request identity")
        n = sample.get("generated_tokens")
        if (not positive_number(sample.get("wall_ms")) or type(n) is not int or n <= 0
                or type(sample.get("cold")) is not bool or sample.get("ok") is not True
                or sample.get("complete") is not True):
            raise ValueError(f"{label} has an incomplete, failed or malformed run")
        slot = groups.setdefault(frame, {"cold_ms": [], "warm_ms": [], "tokens": set()})
        slot["cold_ms" if sample["cold"] else "warm_ms"].append(sample["wall_ms"])
        slot["tokens"].add(n)
    for slot in groups.values():
        if len(slot["warm_ms"]) < warm_min or len(slot["tokens"]) != 1:
            raise ValueError(f"{label} needs a fixed generated length and {warm_min} warm runs per request")
    if not any(slot["cold_ms"] for slot in groups.values()):
        raise ValueError(f"{label} must report first-run timing separately")
    return ids[1], device, groups


def compare(sdk, candidate, *, max_warm_ratio, warm_min=3):
    if not positive_number(max_warm_ratio) or max_warm_ratio < 1:
        raise ValueError("maximum ratio must be at least 1.0")
    if type(warm_min) is not int or warm_min < 2:
        raise ValueError("at least two warm samples are needed per request")
    w0, d0, a = summarize(sdk, "sdk", warm_min)
    w1, d1, b = summarize(candidate, "standalone", warm_min)
    if (w0, d0) != (w1, d1) or a.keys() != b.keys():
        raise ValueError("receipts must use the same weights, device and request set")
    rows = []
    for request_id in sorted(a):
        u, v = a[request_id], b[request_id]
        if u["tokens"] != v["tokens"]:
            raise ValueError("different emitted token counts; cannot compare speed")
        su, sv = statistics.median(u["warm_ms"]), statistics.median(v["warm_ms"])
        ratio = sv / su
        tail = max(v["warm_ms"]) / max(u["warm_ms"])
        rows.append(dict(request_sha256=request_id, generated_tokens=next(iter(u["tokens"])),
                         sdk_warm_ms=su, standalone_warm_ms=sv, median_ratio=ratio,
                         max_ratio=tail, sdk_cold_ms=u["cold_ms"], standalone_cold_ms=v["cold_ms"],
                         sdk_warm_runs=len(u["warm_ms"]), standalone_warm_runs=len(v["warm_ms"]),
                         within_ratio=max(ratio,tail)<=max_warm_ratio))
    return dict(passed=all(row["within_ratio"] for row in rows),
                max_warm_ratio=max_warm_ratio, requests=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sdk", type=Path)
    p.add_argument("standalone", type=Path)
    p.add_argument("--max-warm-ratio", type=float, required=True)
    p.add_argument("--min-warm-runs", type=int, default=3)
    args = p.parse_args()
    try:
        r = compare(json.loads(args.sdk.read_text(encoding="utf-8")),
                    json.loads(args.standalone.read_text(encoding="utf-8")),
                    max_warm_ratio=args.max_warm_ratio, warm_min=args.min_warm_runs)
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        p.exit(2, f"{exc}\n")
    print(json.dumps(r, indent=2))
    return 0 if r["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
