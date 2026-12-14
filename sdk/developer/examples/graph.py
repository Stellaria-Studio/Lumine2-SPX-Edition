# SPDX-License-Identifier: Apache-2.0
"""A reproducible fork/join graph with independent expected bytes."""
import json
import struct
import sys
from pathlib import Path

shape = [512, 256]
tensor = dict(shape=shape, codec='F32', dtype=0)
def data(value):
    return struct.pack('<f',value).hex()*(shape[0]*shape[1])
def arg(value):
    return dict(tensor, hex=data(value))

graph = {
    "nodes": [
        dict(semantic="elementwise.add", inputs=[arg(1),arg(2)], outputs=[tensor]),
        dict(semantic="elementwise.multiply", inputs=[arg(4),arg(1)], outputs=[tensor]),
        dict(semantic="elementwise.divide", inputs=[], dependencies=[0,1], outputs=[tensor])
    ],
    "expected":[data(3/4)]
}
Path(sys.argv[1]).write_text(json.dumps(graph), encoding="utf-8")
