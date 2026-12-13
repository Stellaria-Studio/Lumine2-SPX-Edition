"""Offline preflight. Pass the trusted key digest out of band."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser()
    for item in ('qualifier','library','signature','public_key'):
        parser.add_argument(item,type=Path)
    parser.add_argument('--trusted-key-sha256',required=True)
    args = parser.parse_args()
    if not shutil.which('openssl'):
        parser.error('OpenSSL is required for signature verification')
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        key = root/'publisher.pem'
        key.write_bytes(args.public_key.read_bytes())
        if hashlib.sha256(key.read_bytes()).hexdigest()!=args.trusted_key_sha256:
            parser.error('Untrusted publisher')
        if args.library.suffix not in ('.dll','.dylib','.so'):
            parser.error('A shared library is required')
        plugin = root/('sample'+args.library.suffix)
        shutil.copyfile(args.library,plugin)
        subprocess.run(['openssl','dgst','-sha256','-verify',str(key),'-signature',
                        str(args.signature.resolve()),str(plugin)],check=True,timeout=15)
        print('artifactSha256',hashlib.sha256(plugin.read_bytes()).hexdigest(),flush=True)
        subprocess.run([str(args.qualifier.resolve()),str(plugin.resolve())],cwd=root,timeout=15,check=True)


if __name__=='__main__':
    main()
