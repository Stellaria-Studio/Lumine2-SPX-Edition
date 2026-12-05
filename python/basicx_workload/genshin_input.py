"""Client for the narrowly scoped, user-installed Windows game input task."""

import ctypes as C
from ctypes import wintypes as W
import os
from pathlib import Path
import struct
import subprocess
from time import perf_counter, sleep

from .rolling_control import InputRejected, InputTransportDisconnected


TASK = 'Stellaria BasicX Genshin Input'
PROGRAM = 'Stellaria_BasicX_GenshinInput.exe'
_MESSAGE = struct.Struct('<QIIiiII')
_BUTTONS = {'left':0,'right':1,'middle':2}
_KEYS = {'escape':0x1b,'esc':0x1b,'shift':0x10,'lshift':0x10,'space':0x20,
         'left':0x25,'up':0x26,'right':0x27,'down':0x28}


class GenshinInput:
    def __init__(self, hwnd, pid):
        import win32api
        import win32con
        import win32security

        self.hwnd,self.pid,self.pipe = hwnd,pid,None
        folder = os.environ.get('ProgramW6432') or os.environ['ProgramFiles']
        self.executable = (Path(folder)/TASK/PROGRAM).resolve(strict=True)
        self.kernel = C.WinDLL('kernel32',use_last_error=True)
        self.kernel.ProcessIdToSessionId.argtypes = [W.DWORD,C.POINTER(W.DWORD)]
        self.kernel.GetNamedPipeServerProcessId.argtypes = [W.HANDLE,C.POINTER(W.ULONG)]
        token = win32security.OpenProcessToken(win32api.GetCurrentProcess(),win32con.TOKEN_QUERY)
        try:
            sid,_ = win32security.GetTokenInformation(token,win32security.TokenUser)
            user = win32security.ConvertSidToStringSid(sid)
        finally:
            token.Close()
        session = W.DWORD()
        if not self.kernel.ProcessIdToSessionId(os.getpid(),C.byref(session)) or not session.value:
            raise RuntimeError('The game input bridge needs an interactive Windows session')
        self.address = rf'\\.\pipe\Stellaria.BasicX.GenshinInput.v1.{user}.{session.value}'
        self.connect()

    def connect(self):
        import psutil
        import pywintypes
        import win32file

        if self.pipe is not None:
            return
        start = perf_counter()
        launched = False
        while perf_counter()-start < 4:
            try:
                # The server may identify the client. This connection does not
                # provide a token that a pipe server can impersonate.
                pipe = win32file.CreateFile(self.address,0x00100083,0,None,3,0x00110000,None)
            except pywintypes.error as failure:
                if failure.winerror not in (2,231):
                    raise RuntimeError('Could not connect to the game input task') from failure
                if not launched:
                    command = Path(os.environ['SystemRoot'])/'System32'/'schtasks.exe'
                    try:
                        subprocess.run([str(command),'/Run','/TN',TASK], check=True, timeout=4,
                                       stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                                       creationflags=subprocess.CREATE_NO_WINDOW)
                    except (OSError,subprocess.SubprocessError) as error:
                        raise RuntimeError('The Windows game input task could not start') from error
                    launched = True
                sleep(.04)
                continue
            try:
                server = W.ULONG()
                if not self.kernel.GetNamedPipeServerProcessId(int(pipe),C.byref(server)):
                    raise RuntimeError('Could not identify the game input process')
                image = Path(psutil.Process(server.value).exe()).resolve(strict=True)
                if image!=self.executable:
                    raise RuntimeError('The game input endpoint is owned by an unexpected executable')
            except BaseException:
                pipe.Close()
                raise
            self.pipe = pipe
            try:
                if not self._submit(0):
                    raise RuntimeError('The game input task rejected the selected game window')
            except BaseException:
                self.close()
                raise
            return
        raise RuntimeError('Timed out waiting for the Windows game input task')

    def close(self):
        if self.pipe is not None:
            self.pipe.Close()
            self.pipe = None

    def prepare(self):
        try:
            if self._submit(0):
                return
        except InputTransportDisconnected:
            pass
        self.close()
        self.connect()

    def keep_alive(self):
        return self._submit(0)

    def _submit(self, command, first=0, second=0):
        import pywintypes
        import win32file

        if self.pipe is None:
            return False
        message = _MESSAGE.pack(self.hwnd,self.pid,command,first,second,1,0)
        try:
            status,written = win32file.WriteFile(self.pipe,message)
            if not status and written==len(message):
                status,reply = win32file.ReadFile(self.pipe,4)
                if not status and len(reply)==4:
                    code = int.from_bytes(reply,'little')
                    if code==5 and command:
                        self.close()
                        raise InputRejected('Windows declined an event for the selected game window')
                    return code==0
        except pywintypes.error as error:
            if error.winerror in (109,232,233):  # broken, closing, or disconnected pipe
                self.close()
                raise InputTransportDisconnected('The authorized game input connection expired') from error
        return False

    def set_key(self, key, pressed):
        code = ord(key.upper()) if len(key)==1 and key.isascii() and key.isalnum() else _KEYS.get(key)
        return code is not None and self._submit(1 if pressed else 2,code)

    def set_mouse_button(self, button, pressed):
        code = _BUTTONS.get(button)
        return code is not None and self._submit(3 if pressed else 4,code)

    def move_mouse(self, dx, dy):
        return self._submit(5,dx,dy)

    def scroll(self, clicks):
        return self._submit(6,clicks)
