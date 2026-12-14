"""Enable extended paths only for the local ROCm SDK initializer."""
import os
import runpy
import sys

if __name__ == "__main__":
    sp = os.path.join(sys.prefix, "Lib", "site-packages")
    sys.path.insert(0, '\\\\?\\' + sp)
    sys.argv = ["rocm-sdk", "init"]
    runpy.run_module("rocm_sdk", run_name="__main__")
