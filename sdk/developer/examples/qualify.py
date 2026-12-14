# SPDX-License-Identifier: Apache-2.0
"""End-to-end installed SDK qualification using a real user-supplied archive."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sdk = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('model', type=Path)
args = parser.parse_args()


def cli(*argv, reject=None):
    result = subprocess.run([sys.executable, sdk/'bin/basicx', *map(str,argv)],
                            capture_output=True, text=True)
    if reject:
        if not result.returncode or reject not in result.stderr:
            raise RuntimeError('Expected rejection: '+reject+' '+result.stderr)
        return
    if result.returncode:
        raise RuntimeError(result.stderr)
    return json.loads(result.stdout)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    os.environ['BASICX_DEVELOPER_HOME'] = str(root/'state')
    module = root/'sample.so'
    source = sdk/'examples/host.c'
    isolated = (sdk/'platforms/linux-x86_64/bin/basicx-linux-cpu').exists() or (sdk/'bin/basicx-linux-cpu').exists()
    if sys.platform=='linux' and isolated:
        # Synthetic sentinel and socket creation only. No network request.
        marker = root/'marker'
        marker.write_text('must not be readable')
        source = root/'check.c'
        source.write_text("""
#include <stdio.h>
#include <unistd.h>
#include <sys/socket.h>
#include <errno.h>
#include "host.c"
__attribute__((constructor)) static void check_limits(void) {
    if(fopen(""" + json.dumps(str(marker)) + ""","r") || errno!=EACCES) _exit(90);
    if(fopen("forbidden","w") || errno!=EACCES) _exit(91);
    if(socket(AF_INET, SOCK_STREAM, 0)>=0 || errno!=EPERM) _exit(92);
}
""")
    subprocess.run(['cc','-O3','-shared','-fPIC','-DBASICX_TEST_REJECTION','-I',sdk/'include',
                    '-I',sdk/'examples',source,'-lm','-o',module], check=True)
    inv = cli('model','inspect',args.model,'--verify')
    require(inv['payloads_verified'],'Unverified archive')
    choices = [t for t in inv['tensors'] if t['codec']=='INT3' and t['group']==64 and
               t['scale']=='FP16' and t['layout']=='dense.le.row' and t['shape'][1]<=32768 and
               t['shape'][1]%64==0 and t['shape'][0]<=262144 and t['bytes']<200<<20]
    require(choices,'No compatible INT3 projection')
    index = min(choices,key=lambda t:t['bytes'])['index']
    cli('backend','register',module,'--developer','--name','sample')
    inventory = cli('backend','validate','sample')
    require(len(inventory['realizations'])==2,'Expected both controls')
    request = ['backend','evaluate','sample','--model',args.model,'--index',index,'--trials',5]
    baseline = cli(*request,'--profile','baseline')
    require(not baseline['regions'][0]['candidates'],'Unexpected candidate in baseline')
    candidate = cli(*request,'--profile','candidate','--candidate','host.int3.grouped')
    require(candidate['regions'][0]['selected']=='host.int3.grouped','Candidate not executed')
    cli(*request,'--profile','candidate','--candidate','negative.control',reject='failed eligibility')
    hybrid = cli(*request)
    rows = {x['id']:x for x in hybrid['regions'][0]['candidates']}
    require(rows['host.int3.grouped']['eligible'] and not rows['negative.control']['eligible'],
            'Numerical gate failed')
    require(cli('backend','report','sample')==hybrid,'Report mismatch')
    module.write_bytes(b'changed')
    cli('backend','report','sample',reject='requalify')
    print(json.dumps(dict(verified_tensors=len(inv['tensors']),candidate=candidate,
                          baseline=baseline,hybrid=hybrid,stale_rejected=True,
                          landlock_controls=sys.platform=='linux' and isolated),indent=2))
