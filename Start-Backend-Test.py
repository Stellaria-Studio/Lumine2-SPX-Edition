"""Launch the desktop in a developer-only session with this SDK interpreter."""
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__':
    runtime = Path(__file__).resolve().parent/'Runtime'/'python.exe'
    if not runtime.is_file():
        sys.exit('Extract the full Windows desktop package before launching this script.')
    sys.exit(subprocess.call([str(runtime),'-I','-B','-X','utf8','-c',
        'from lumine2_product.app import backend_entry; backend_entry()',
        sys.executable,*sys.argv[1:]]))
