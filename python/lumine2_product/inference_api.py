# SPDX-License-Identifier: Apache-2.0
"""Python bindings for the public BasicX for Lumine inference SDK."""

import ctypes as C
import json
from pathlib import Path


PNG, JPEG, RGB, RGBA, BGRA = range(1,6)
EXECUTED, NO_PROGRESS, REJECTED, SKIPPED = range(1,5)
ACTION_ONLY, REASONING_CONTEXT = 1,2
SUPPORTS_RAW_FRAME, SUPPORTS_EXECUTION_FEEDBACK = 8,16
U32, U64, P = C.c_uint32,C.c_uint64,C.c_void_p


class EngineConfig(C.Structure):
    _fields_ = [(key,U32) for key in ('size','api_version','loopback_port','timeout_ms')]


class Capabilities(C.Structure):
    _fields_ = [(key,U32) for key in ('size','context_tokens','flags','max_image_bytes','max_output_tokens')]


class SessionConfig(C.Structure):
    _fields_ = [('size',U32),('system_prompt_bytes',U32),('system_prompt_utf8',C.c_char_p)]


class Request(C.Structure):
    _fields_ = [('size',U32),('flags',U32),('image_format',U32),('image_bytes',U32),('image',P),
                ('followup_utf8',C.c_char_p),('followup_bytes',U32),('max_tokens',U32),('observation_index',U64)]


class FrameRequest(C.Structure):
    _fields_ = [('size',U32),('width',U32),('height',U32),('stride',U32),('request',Request)]


class Completion(C.Structure):
    _fields_ = [('size',U32),('http_status',U32),('response_bytes',U32),('cancelled',U32),('elapsed_ms',C.c_double)]


class Metrics(C.Structure):
    _fields_ = [('size',U32),('in_flight',U32),('submitted',U64),('completed',U64),('failed',U64),('cancelled',U64),
                ('last_round_trip_ms',C.c_double)]


def load_library(path):
    library = C.CDLL(str(Path(path).resolve(strict=True)))
    signatures = {
        'engine_create':(C.POINTER(EngineConfig),C.POINTER(P)),
        'engine_get_capabilities':(P,C.POINTER(Capabilities)), 'engine_destroy':(P,),
        'session_create':(P,C.POINTER(SessionConfig),C.POINTER(P)),
        'session_submit':(P,C.POINTER(Request),C.POINTER(U64)),
        'session_submit_frame':(P,C.POINTER(FrameRequest),C.POINTER(U64)),
        'session_poll':(P,U64,C.POINTER(Completion),P,U32), 'session_cancel':(P,U64),
        'session_report_action':(P,U64,U32),'session_reset':(P,),
        'session_get_metrics':(P,C.POINTER(Metrics)),'session_destroy':(P,),
    }
    for name,parameters in signatures.items():
        function = getattr(library,'bx_'+name)
        function.argtypes = parameters
        function.restype = None if name.endswith('destroy') else C.c_int
    return library


def check(status):
    if status != 0:
        raise RuntimeError(f'BasicX SDK returned status {status}')


class Session:
    """Connect to an existing loopback BasicX service. Owns one live context."""

    def __init__(self, port, *, system='', timeout_ms=60000, library_path=None):
        if not 1<=port<=65535 or not 50<=timeout_ms<=120000:
            raise ValueError('Invalid loopback port or timeout')
        if library_path is None:
            library_path = Path(__file__).with_name('BasicXInference.dll')
        self.library = load_library(library_path)
        self.engine,self.session = P(),P()
        settings = EngineConfig(C.sizeof(EngineConfig),1,port,timeout_ms)
        check(self.library.bx_engine_create(C.byref(settings),C.byref(self.engine)))
        try:
            self.capabilities = Capabilities(C.sizeof(Capabilities))
            check(self.library.bx_engine_get_capabilities(self.engine,C.byref(self.capabilities)))
            text = system.encode('utf-8')
            config = SessionConfig(C.sizeof(SessionConfig),len(text),text)
            check(self.library.bx_session_create(self.engine,C.byref(config),C.byref(self.session)))
        except BaseException:
            self.close()
            raise

    def submit(self, image, image_format, *, extent=None, followup='', flags=ACTION_ONLY,
               max_tokens=65, observation_index=0):
        if not image or len(image)>self.capabilities.max_image_bytes or not 0<=observation_index<1<<63:
            raise ValueError('Invalid observation data or index')
        if not 0<max_tokens<=self.capabilities.max_output_tokens or flags not in (0,1,2,3):
            raise ValueError('Invalid generation flags or token limit')
        if extent is not None and (len(extent)!=3 or any(type(value) is not int or not 0<value<=0xFFFFFFFF
                                                       for value in extent)):
            raise ValueError('A raw frame needs positive width, height and stride')
        if image_format not in (PNG,JPEG,RGB,RGBA,BGRA):
            raise ValueError('Unsupported image format')
        text = followup.encode('utf-8')
        storage = C.create_string_buffer(image,len(image))
        request = Request(C.sizeof(Request),flags,image_format,len(image),C.addressof(storage),text,len(text),
                          max_tokens,observation_index)
        identity = U64()
        if extent is None:
            check(self.library.bx_session_submit(self.session,C.byref(request),C.byref(identity)))
        else:
            frame = FrameRequest(C.sizeof(FrameRequest),*extent,request)
            check(self.library.bx_session_submit_frame(self.session,C.byref(frame),C.byref(identity)))
        return identity.value

    def poll(self, identity):
        """Return None while pending, then (completion metadata, JSON body)."""
        completion = Completion(C.sizeof(Completion))
        status = self.library.bx_session_poll(self.session,identity,C.byref(completion),None,0)
        if status == 1:
            return None
        if status == 2:
            buffer = C.create_string_buffer(completion.response_bytes)
            check(self.library.bx_session_poll(self.session,identity,C.byref(completion),buffer,len(buffer)))
            return completion,json.loads(buffer.raw)
        check(status)
        return completion,None

    def metrics(self):
        result = Metrics(C.sizeof(Metrics))
        check(self.library.bx_session_get_metrics(self.session,C.byref(result)))
        return result

    def cancel(self, identity):
        check(self.library.bx_session_cancel(self.session,identity))

    def report_action(self, identity, outcome):
        if outcome not in (EXECUTED,NO_PROGRESS,REJECTED,SKIPPED):
            raise ValueError('Unsupported action outcome')
        check(self.library.bx_session_report_action(self.session,identity,outcome))

    def reset(self):
        check(self.library.bx_session_reset(self.session))

    def close(self):
        if self.session:
            self.library.bx_session_destroy(self.session)
            self.session = P()
        if self.engine:
            self.library.bx_engine_destroy(self.engine)
            self.engine = P()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
