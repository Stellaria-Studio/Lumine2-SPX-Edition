"""BasicX 0B01 private-network pairing utility. No network enrollment service."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
from ipaddress import IPv4Address
import json
import os
from pathlib import Path
import subprocess
import uuid

from basicx_workload.paired_service import PairedClient, discover, _address


def issue(output, host, port, count):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID, ExtendedKeyUsageOID
    from cryptography.hazmat.primitives.serialization import Encoding
    host = _address(host)
    if not 1 <= port <= 65535 or not 1 <= count <= 64:
        raise ValueError('Invalid port or client count')
    output.mkdir(mode=0o700,parents=True,exist_ok=False)
    if os.name=='nt':
        import csv
        identity = next(csv.reader([subprocess.check_output([str(Path(os.environ['SystemRoot'])/'System32'/'whoami.exe'),'/user','/fo','csv','/nh'],text=True).strip()]))[-1]
        if not identity.startswith('S-1-'):
            raise ValueError('Cannot determine private directory owner')
        subprocess.run([str(Path(os.environ['SystemRoot'])/'System32'/'icacls.exe'),str(output),'/inheritance:r','/grant:r','*'+identity+':(OI)(CI)F'],check=True)
    now = datetime.now(timezone.utc)

    def certificate(name, issuer=None, purpose=None):
        key = ec.generate_private_key(ec.SECP256R1())
        subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME,name)])
        builder = (x509.CertificateBuilder().subject_name(subject)
                   .issuer_name(issuer[0].subject if issuer else subject)
                   .public_key(key.public_key()).serial_number(x509.random_serial_number())
                   .not_valid_before(now-timedelta(minutes=5)).not_valid_after(now+timedelta(days=90))
                   .add_extension(x509.BasicConstraints(ca=not issuer,path_length=None if issuer else 0),True)
                   .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()),False))
        if issuer:
            builder = builder.add_extension(x509.ExtendedKeyUsage([purpose]),False)
            if purpose==ExtendedKeyUsageOID.SERVER_AUTH:
                builder = builder.add_extension(x509.SubjectAlternativeName([x509.IPAddress(IPv4Address(host))]),False)
        else:
            builder = builder.add_extension(x509.KeyUsage(False,False,False,False,False,True,True,False,False),True)
        signer = issuer[1] if issuer else key
        builder = builder.add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(signer.public_key()),False)
        return builder.sign(signer,hashes.SHA256()),key

    ca = certificate('BasicX '+uuid.uuid4().hex)

    def write(label, purpose):
        folder = output/label
        folder.mkdir(mode=0o700)
        cert,key = certificate(label,ca,purpose)
        (folder/'ca.pem').write_bytes(ca[0].public_bytes(Encoding.PEM))
        (folder/'cert.pem').write_bytes(cert.public_bytes(Encoding.PEM))
        target = folder/'key.pem'
        with os.fdopen(os.open(target,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600),'wb') as file:
            file.write(key.private_bytes(Encoding.PEM,serialization.PrivateFormat.PKCS8,serialization.NoEncryption()))
        return cert.fingerprint(hashes.SHA256()).hex()

    write('server',ExtendedKeyUsageOID.SERVER_AUTH)
    clients = []
    for i in range(count):
        label = f'client-{i+1:02}'
        clients.append(write(label,ExtendedKeyUsageOID.CLIENT_AUTH))
        (output/label/'client.json').write_text(json.dumps(dict(host=host,port=port,
            ca_sha256=hashlib.sha256((output/label/'ca.pem').read_bytes()).hexdigest())))
    (output/'server'/'server.json').write_text(json.dumps(dict(host=host,cert='cert.pem',
        key='key.pem',ca='ca.pem',clients=clients),indent=2))
    print('CA SHA-256',hashlib.sha256((output/'server'/'ca.pem').read_bytes()).hexdigest())
    print('Use separate private folders per device. Valid until',ca[0].not_valid_after_utc)


def connect(config):
    data = json.loads(config.read_bytes())
    directory = config.parent
    ca = directory/'ca.pem'
    if hashlib.sha256(ca.read_bytes()).hexdigest()!=data['ca_sha256']:
        raise ValueError('Wrong trust anchor')
    return PairedClient(data['host'],data['port'],directory/'cert.pem',directory/'key.pem',ca,timeout=120)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True,dest='cmd')
    create = commands.add_parser('create')
    create.add_argument('interface')
    create.add_argument('folder',type=Path)
    create.add_argument('--clients',type=int,default=1)
    create.add_argument('--port',type=int,default=8765)
    commands.add_parser('discover').add_argument('interface')
    check = commands.add_parser('check')
    check.add_argument('config',type=Path)
    check.add_argument('--frame',type=Path)
    args = parser.parse_args()
    if args.cmd=='create':
        issue(args.folder,args.interface,args.port,args.clients)
    elif args.cmd=='discover':
        print(json.dumps(discover(args.interface),indent=2))
    else:
        client = connect(args.config)
        try:
            health = client.reconnect()
            print(json.dumps(health,indent=2))
            if args.frame:
                import base64
                url = 'data:image/png;base64,'+base64.b64encode(args.frame.read_bytes()).decode()
                packet = dict(max_tokens=65,messages=[dict(role='system',content='Observe the frame.'),
                    dict(role='user',content=[dict(type='image_url',image_url=dict(url=url))])])
                response = client.submit('/v1/chat/completions',json.dumps(packet).encode(),identity=uuid.uuid4().hex)
                print(response.status,response.read().decode())
                if response.status!=200:
                    raise RuntimeError('Observation failed. No automatic replay.')
        finally:
            client.close()


if __name__=='__main__':
    main()
