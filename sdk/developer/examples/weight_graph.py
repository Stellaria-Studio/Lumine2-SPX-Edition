# SPDX-License-Identifier: Apache-2.0
"""Build an independent reference for a packed projection followed by a native add."""
import argparse
import ctypes as C
import json
from pathlib import Path
import struct
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model",type=Path)
parser.add_argument("graph",type=Path)
args = parser.parse_args()
target,reader = {"linux":("linux-x86_64","libBasicXReader.so"),
                 "win32":("windows-x86_64","BasicXReader.dll"),
                 "darwin":("macos-arm64","libBasicXReader.dylib")}[sys.platform]
directory = root/"platforms"/target if (root/"platforms").exists() else root
lib = C.CDLL(str(directory/"bin"/reader))


def function(name, result, *parameters):
    fn = getattr(lib,"basicx_spx_"+name+"_v1")
    fn.argtypes = parameters
    fn.restype = result
    return fn


info = json.loads(subprocess.check_output([sys.executable,root/"bin/basicx","model","inspect",args.model]))
tensor = min((t for t in info["tensors"] if t["codec"]=="INT3" and t["group"]==64 and
              t["layout"]=="dense.le.row" and t["shape"][1]%64==0 and t["shape"][1]<=32768
              and t["shape"][0]<=262144),key=lambda t:t["bytes"])
n,k = tensor["shape"]
index = tensor["index"]
ptr,u64 = C.c_void_p,C.c_uint64
decode = function("reader_decode",C.c_int,ptr,u64,u64,u64,C.POINTER(C.c_float))
archive = function("container_open",ptr,C.c_char_p)(str(args.model.resolve()).encode())
if not archive:
    raise ValueError("Archive open failed")
try:
    handle = function("reader_create",ptr,ptr)(archive)
    if not handle:
        raise ValueError("Missing reader")
    try:
        # A one-hot activation picks a single column. Check every output row
        # against the offline reader without materializing a dense weight tensor.
        expected = bytearray()
        value = C.c_float()
        for row in range(n):
            if not decode(handle,index,row*k+31,1,C.byref(value)):
                raise ValueError("Reader failed")
            expected.extend(struct.pack("<f",value.value+1.0))
    finally:
        function("reader_close",None,ptr)(handle)
finally:
    function("container_close",None,ptr)(archive)
one = struct.pack("<f",1).hex()
output = dict(shape=[1,n],dtype=0,codec="F32")
x = dict(output,shape=[1,k],hex="00000000"*31+one+"00000000"*(k-32))
nodes = [
    dict(semantic="matrix.packed_linear",inputs=[x,dict(tensor=index,field=0),dict(tensor=index,field=1)],
         parameters=dict(codec="INT3",group_size=64,tensor_scale=1.0),outputs=[output]),
    dict(semantic="elementwise.add",inputs=[dict(output,hex=one*n)],dependencies=[0],outputs=[output])]
args.graph.write_text(json.dumps(dict(nodes=nodes,expected=[expected.hex()])),encoding="utf-8")
print(json.dumps(dict(index=index,rows=n,columns=k,sha256=tensor["sha256"])))
