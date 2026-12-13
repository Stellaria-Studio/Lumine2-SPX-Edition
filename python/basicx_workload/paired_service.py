"""Explicitly paired inference transport for BasicX service owners."""
from contextlib import contextmanager
from hashlib import sha256
from http.client import HTTPSConnection
from http.server import ThreadingHTTPServer
from ipaddress import IPv4Address, IPv4Network
from threading import BoundedSemaphore
import json
import re
import ssl


def _address(host):
    address = IPv4Address(host)
    if not any(address in IPv4Network(net) for net in ('127.0.0.0/8','10.0.0.0/8','172.16.0.0/12','192.168.0.0/16')):
        raise ValueError('Select a loopback or private interface address')
    return str(address)


class PairedEndpoint:
    """Server identity and trust anchor. The session table additionally pins each client."""
    def __init__(self, host, certificate, key, client_ca):
        self.host = _address(host)
        self.context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.context.minimum_version = ssl.TLSVersion.TLSv1_3
        self.context.load_cert_chain(certificate,key)
        self.context.load_verify_locations(cafile=client_ca)
        self.context.verify_mode = ssl.CERT_REQUIRED
        self.context.num_tickets = 0

    def serve(self, port, handler, peers):
        if not 1<=len(peers)<=64 or any(not re.fullmatch('[a-f0-9]{64}',p) for p in peers):
            raise ValueError('Pair each session to a distinct client certificate SHA-256')
        capacity = BoundedSemaphore(min(128,len(peers)*4+4))
        context = self.context

        class Server(ThreadingHTTPServer):
            def process_request(self, request, address):
                if not capacity.acquire(blocking=False):
                    self.shutdown_request(request)
                    return
                try:
                    super().process_request(request,address)
                except BaseException:
                    capacity.release()
                    raise

            def process_request_thread(self, request, address):
                try:
                    request.settimeout(5)
                    with context.wrap_socket(request,server_side=True) as channel:
                        digest = sha256(channel.getpeercert(binary_form=True)).hexdigest()
                        if digest in peers:
                            # Complete the handshake away from the accept loop.
                            channel.inference_session = peers[digest]
                            super().process_request_thread(channel,address)
                except (OSError,ssl.SSLError):
                    request.close()
                finally:
                    capacity.release()

        return Server((self.host,port),handler)


class PairedClient:
    """One verified HTTPS stream. Never automatically retry a state-changing request."""
    def __init__(self, host, port, certificate, key, server_ca, *, timeout=30):
        context = ssl.create_default_context(cafile=server_ca)
        context.minimum_version = ssl.TLSVersion.TLSv1_3
        context.load_cert_chain(certificate,key)
        self.connection = HTTPSConnection(_address(host),port,context=context,timeout=timeout)
        self.session = self.sequence = None

    def reconnect(self):
        self.connection.close()
        self.connection.request('GET','/health')
        response = self.connection.getresponse()
        data = response.read()
        if response.status!=200:
            raise RuntimeError('Inference service unavailable')
        info = json.loads(data)
        self.session,self.sequence = info['session_id'],info['next_sequence']
        return info

    def submit(self, path, body, *, identity, content_type='application/json'):
        if self.sequence is None:
            raise RuntimeError('Check the session before submitting more work')
        headers = {'X-BasicX-Session':self.session,'X-BasicX-Sequence':str(self.sequence),
                   'X-Evaluation-Request-Id':identity,'Content-Type':content_type}
        self.sequence = None
        self.connection.request('POST',path,body=body,headers=headers)
        result = self.connection.getresponse()
        if result.status==200:
            self.sequence = int(headers['X-BasicX-Sequence'])+1
        return result

    def cancel(self, identity, sequence):
        if not self.session:
            raise RuntimeError('Check the session before cancellation')
        headers = {'X-BasicX-Session':self.session,'X-BasicX-Sequence':str(sequence),
                   'Content-Type':'application/json'}
        self.connection.request('POST','/basicx/cancel',body=json.dumps({'id':identity}),headers=headers)
        return self.connection.getresponse()

    def close(self):
        self.connection.close()


SERVICE_TYPE = '_basicx._tcp.local.'


@contextmanager
def announce(interface, port, name):
    """Publish an endpoint hint on the selected interface, without pairing material."""
    import zeroconf as zc
    if not re.fullmatch('[a-zA-Z0-9_-]{1,48}',name) or not 0<port<=65535:
        raise ValueError('Invalid DNS-SD instance or port')
    host = _address(interface)
    service = zc.ServiceInfo(SERVICE_TYPE,name+'.'+SERVICE_TYPE,port=port,
        addresses=[IPv4Address(host).packed],properties={'protocol':'1','transport':'mtls'},
        server=name+'.local.')
    network = zc.Zeroconf(interfaces=[host],ip_version=zc.IPVersion.V4Only)
    try:
        network.register_service(service)
        try:
            yield
        finally:
            network.unregister_service(service)
    finally:
        network.close()


def discover(interface, *, seconds=2.):
    """Return untrusted hints. Discovery never opens an inference connection."""
    import zeroconf as zc
    from queue import Empty, Queue
    from time import monotonic
    if not 0<seconds<=15:
        raise ValueError('Discovery needs a bounded interval')
    pending = Queue(maxsize=128)
    def observe(zeroconf,service_type,name,state_change):
        from queue import Full
        try:
            pending.put_nowait((name,state_change))
        except Full:
            pass

    found = {}
    host = _address(interface)
    network = zc.Zeroconf(interfaces=[host],ip_version=zc.IPVersion.V4Only)
    try:
        browser = zc.ServiceBrowser(network,SERVICE_TYPE,handlers=[observe])
        try:
            deadline = monotonic()+seconds
            while (remaining:=deadline-monotonic())>0:
                try:
                    name,event = pending.get(timeout=remaining)
                except Empty:
                    break
                found.pop(name,None)
                instance = name.removesuffix('.'+SERVICE_TYPE)
                if (event==zc.ServiceStateChange.Removed or not re.fullmatch('[a-zA-Z0-9_-]{1,48}',instance)
                        or len(found)>=64):
                    continue
                info = network.get_service_info(SERVICE_TYPE,name,
                    timeout=max(1,min(350,int((deadline-monotonic())*1000))))
                if (info is None or not info.port or info.properties.get(b'protocol')!=b'1'
                        or info.properties.get(b'transport')!=b'mtls'):
                    continue
                for address in info.parsed_addresses(zc.IPVersion.V4Only):
                    try:
                        peer = _address(address)
                    except ValueError:
                        continue
                    if IPv4Address(peer).is_loopback==IPv4Address(host).is_loopback:
                        found[name] = dict(instance=instance,host=peer,port=info.port,verified=False)
                        break
        finally:
            browser.cancel()
    finally:
        network.close()
    return [found[k] for k in sorted(found)]


def paired_settings(config):
    import json
    import re
    config = config.resolve(strict=True)
    data = json.loads(config.read_text(encoding='utf-8'))
    if isinstance(data,dict) and 'client' in data and 'clients' not in data:
        data['clients'] = [data.pop('client')]
    if (not isinstance(data,dict) or set(data)!={'host','cert','key','ca','clients'}
            or not all(isinstance(data[k],str) and data[k] for k in ('host','cert','key','ca'))
            or not isinstance(data['clients'],list) or not 1<=len(data['clients'])<=64
            or not all(isinstance(v,str) and re.fullmatch('[a-f0-9]{64}',v) for v in data['clients'])
            or len(set(data['clients']))!=len(data['clients'])):
        raise ValueError('Expected host, cert, key, ca and distinct pinned client SHA-256 digests')
    for field in ('cert','key','ca'):
        data[field] = str((config.parent/data[field]).resolve(strict=True))
    return data
