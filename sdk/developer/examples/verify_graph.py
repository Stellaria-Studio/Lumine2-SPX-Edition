# SPDX-License-Identifier: Apache-2.0
"""Validate an installed SDK. No weights, developer credentials or imports from BasicX."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("module", type=Path, help="Release build of views.c")
args = parser.parse_args()


def require(value, message):
    if not value:
        raise RuntimeError(message)


def cli(*args, reject=None):
    p = subprocess.run([sys.executable, root/"bin/basicx", *map(str,args)],
                       text=True, capture_output=True)
    if reject:
        require(p.returncode and reject in p.stderr, "Expected rejection "+reject+" "+p.stderr)
        return
    require(not p.returncode, p.stderr)
    return json.loads(p.stdout)


with tempfile.TemporaryDirectory() as scratch:
    tmp = Path(scratch)
    os.environ["BASICX_DEVELOPER_HOME"] = str(tmp/"state")
    module = tmp/args.module.name
    shutil.copyfile(args.module,module)
    graph = tmp/"fork.json"
    subprocess.run([sys.executable,root/"examples/graph.py",graph],check=True)
    req = cli("backend","requirements")
    require("elementwise.divide" in req["semantics"] and "state.kv_append" not in req["semantics"],
            "Incorrect effect contract")
    baseline = cli("run","--graph",graph,"--profile","baseline")["regions"][0]
    native = "stsl.cpu.add+stsl.cpu.mul+stsl.cpu.div"
    require(baseline["baseline"]==native and not baseline["artifact"], "Missing native baseline")
    cli("backend","register",module,"--developer","--name","views","--gpu",
        "--local-gpu-sha256","0"*64,reject="exact reviewed digests")
    cli("backend","register",module,"--developer","--name","views")
    evaluate = ["backend","evaluate","views","--graph",graph]
    mixed = "add.contiguous+multiply.contiguous+stsl.cpu.div"
    forced = cli(*evaluate,"--profile","candidate","--candidate",mixed)["regions"][0]
    require(forced["selected"]==mixed, "Missing composition")
    hybrid = cli(*evaluate,"--trials",11,"--sessions",2,"--repeat",16)
    first,second = hybrid["regions"]
    require(cli("backend","report","views")==hybrid,"Report readback")
    require(all(r["executed_tasks"]==3 and r["retired_views"]==2 and
                r["completed_repeats"]==16 for r in (first,second)),"Execution or retirement failed")
    require(first["ues_plans_total"]>0,"No scheduler observation")
    require(not hybrid["production_grant"] and hybrid["isolation"]=="sandbox","Isolation failed")
    rows = first["candidates"]
    for rejected in ("add.invalid","add.rank3"):
        require(any(r["id"].startswith(rejected) and not r["eligible"] for r in rows),rejected)
    require(all(not r.get("selected") for r in rows if not r["eligible"] or
                r.get("adopted") is False),"Incompatible route accepted")
    if first["selected"]!="baseline":
        require(second.get("cached_plan") and "baseline_ms" not in second and
                second["selected"]==first["selected"],"Plan reuse failed")
    graph_data = json.loads(graph.read_text())
    graph_data["nodes"][0]["inputs"][0]["strides"]=[1024,5]
    graph.write_text(json.dumps(graph_data))
    cli(*evaluate,reject="invalid tensor span")
    graph_data["nodes"][0]["inputs"][0].pop("strides")
    graph_data["nodes"][2]["dependencies"]=[2]
    graph.write_text(json.dumps(graph_data))
    cli(*evaluate,reject="dependency must precede")
    module.write_bytes(b"changed")
    cli("backend","report","views",reject="requalify")
    print(json.dumps(dict(baseline=baseline,mixed=forced,hybrid=hybrid,
                          rejected=["digest","stride","cycle","changed module"]),indent=2))
