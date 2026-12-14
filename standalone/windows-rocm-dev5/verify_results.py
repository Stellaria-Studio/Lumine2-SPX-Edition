"""Cross-check the complete published sample table. No SDK or GPU required."""
from pathlib import Path
from statistics import median
from collections import defaultdict
import csv
import json
import math


def check_series(rows, stats):
    samples = sorted(ms for _, ms in rows)
    assert len(rows) == stats["n"]
    assert abs(median(samples) - stats["median_ms"]) < 0.0001
    assert max(samples) == stats["max_ms"]
    assert samples[math.ceil(.95 * len(samples))-1] == stats["p95_ms"]
    assert sum(ms < 1000 for ms in samples) == stats["under_1000"]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions")
    root = Path(__file__).resolve().parent
    data = json.loads((root/"evidence.json").read_bytes())
    groups = defaultdict(list)
    with (root/"timings.csv").open(newline="") as fp:
        for row in csv.DictReader(fp):
            series = groups[row["series"]]
            case = int(row["case"])
            assert int(row["index"]) == len(series)+1
            assert 0 <= case <= 2 and int(row["tokens"]) == (17,13,16)[case]
            series.append((case, float(row["wall_ms"])))
    assert set(groups) == set(data["replays"]) | {"pair_new", "pair_old"}
    for label, proof in data["replays"].items():
        check_series(groups[label], proof)
    paired = data["paired"]
    for arm in ("new","old"):
        check_series(groups["pair_"+arm], paired[arm])
    savings = []
    for (i,a),(j,b) in zip(groups["pair_old"], groups["pair_new"], strict=True):
        assert i == j
        savings.append(a-b)
    assert median(savings) > 0
    assert abs(median(savings) - paired["median_saving_ms"]) < .00001
    assert sum(x>0 for x in savings) == paired["wins"]
    print(f"OK: {len(savings)} pairs, {paired['wins']} wins, median delta {median(savings):.3f} ms")
    for name in ("client","alternate_goal","bundle"):
        times = data[name]["request_ms"]
        print(name, "first", times[0], "subsequent median", round(median(times[1:]),3))
