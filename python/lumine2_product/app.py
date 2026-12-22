"""Window selection and desktop UI built against the BasicX Live C ABI."""

import ctypes as C
from ctypes import wintypes as W
import os
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread
import traceback

import psutil
import win32api as api
import win32con as con
import win32gui as gui
import win32process

from basicx_workload.live_settings import LiveSettings
from basicx_workload.window_overlay import OwnerDraw, WindowOutputOverlay
from .desktop_api import (FAILED, READY, STOPPED, THINKING_COMPLETE, THINKING_STREAMING,
                          Options, Snapshot, install_root, sdk_library, verify_window)
from .model_store import LABELS, MANIFEST, download_options, download_choice, install_choice, probe_device


TITLE = 'Lumine 2 SPX Edition    ·    0B02'
PROMPT, SETTINGS = 0x8001, 0x8002
OBSERVATION_HEIGHTS = (0,360,720)
TEXT, MUTED, MINT = (234,237,244),(157,166,184),(172,233,215)
user32 = C.WinDLL('user32', use_last_error=True)
user32.SetTimer.argtypes = (W.HWND,C.c_size_t,W.UINT,C.c_void_p)
user32.SetTimer.restype = C.c_size_t
user32.KillTimer.argtypes = (W.HWND,C.c_size_t)
user32.RegisterHotKey.argtypes = (W.HWND,C.c_int,W.UINT,W.UINT)
user32.UnregisterHotKey.argtypes = (W.HWND,C.c_int)
user32.SetProcessDpiAwarenessContext.argtypes = (C.c_void_p,)
dwmapi = C.WinDLL('dwmapi')
dwmapi.DwmGetWindowAttribute.argtypes = (W.HWND,W.DWORD,C.c_void_p,W.DWORD)
dwmapi.DwmSetWindowAttribute.argtypes = (W.HWND,W.DWORD,C.c_void_p,W.DWORD)
uxtheme = C.WinDLL('uxtheme')
uxtheme.SetWindowTheme.argtypes = (W.HWND,W.LPCWSTR,W.LPCWSTR)


def windows():
    targets = []

    def collect(hwnd,_):
        try:
            if not gui.IsWindowVisible(hwnd) or gui.GetWindowLong(hwnd,con.GWL_EXSTYLE)&con.WS_EX_TOOLWINDOW:
                return
            name = gui.GetWindowText(hwnd).strip()
            _,pid = win32process.GetWindowThreadProcessId(hwnd)
            if not name or pid==os.getpid():
                return
            cloaked = W.DWORD()
            if dwmapi.DwmGetWindowAttribute(hwnd,14,C.byref(cloaked),C.sizeof(cloaked))==0 and cloaked.value:
                return
            if not gui.IsIconic(hwnd):
                left,top,right,bottom = gui.GetClientRect(hwnd)
                if right-left<320 or bottom-top<320:
                    return
            try:
                process = psutil.Process(pid).name()
            except psutil.Error:
                process = str(pid)
            targets.append((hwnd,pid,name,process))
        except gui.error:
            pass  # The window was retired during enumeration.

    gui.EnumWindows(collect,None)
    return sorted(targets,key=lambda entry:(entry[2].casefold(),entry[3],entry[0]))


def capture_png(window,pid):
    import cv2
    from basicx_workload.window_capture import WindowCapture
    verify_window(window,pid)
    with WindowCapture(window,install_root()/'Assets'/'Native'/'Stellaria_BasicX_WindowCapture.dll') as capture:
        pixels,stamp = capture.read(1900)
        ok,png = cv2.imencode('.png',pixels,[cv2.IMWRITE_PNG_COMPRESSION,1])
        if not ok:
            raise ValueError('无法编码画面')
    verify_window(window,pid)
    return png.tobytes(),stamp


from . import preferences, maintenance
from .desktop_panels import Panels
from .model_store import import_model, _load_release, _cache_root


class Desktop(Panels):
    def __init__(self, *, record_overlay=False, backend=None):
        from collections import deque
        self.prefs = preferences.read()
        self.pending_task = ''
        self.log_shortcut = False
        self.task_field = None
        self.events = deque(maxlen=2000)
        self.log_counter = 0
        self.device_info = self.metrics = ''
        self.panel = None
        self.panel_registered = False
        self.backend = backend
        self.cancel_test = Event()
        self.sdk = sdk_library()
        self.record_overlay = record_overlay
        self.instance = api.GetModuleHandle(None)
        font = gui.LOGFONT()
        font.lfFaceName, font.lfHeight, font.lfWeight = 'Microsoft YaHei UI',-16,400
        self.font = gui.CreateFontIndirect(font)
        font.lfHeight, font.lfWeight = -28,650
        self.heading = gui.CreateFontIndirect(font)
        font.lfHeight, font.lfWeight = -13,400
        self.caption = gui.CreateFontIndirect(font)
        self.brushes = {key:gui.CreateSolidBrush(api.RGB(*color)) for key,color in {
            'window':(13,15,20),'surface':(20,23,30),'idle':(29,34,43),'hover':(39,47,59),
            'selected':(30,56,54),'primary':MINT,'primary_down':(138,204,187),'disabled':(25,28,34),
        }.items()}
        self.border = gui.CreatePen(con.PS_SOLID,1,api.RGB(51,59,74))
        self.focus_border = gui.CreatePen(con.PS_SOLID,1,api.RGB(126,201,182))
        self.session = C.c_void_p()
        self.target = None
        self.picker = self.settings = self.overlay = None
        self.options = preferences.sampling(self.prefs)
        self.prompts = SimpleQueue()
        self.enabled = True
        self.hotkey = False
        self.generation = 0
        self.last_snapshot = None
        self.action_sequence = self.thinking_sequence = 0
        self.terminal = False
        self.settings_registered = self.models_registered = False
        self.models = None
        self.model_ready = False
        self.remote_config = None
        self.remote_busy = False
        self.remote_events = SimpleQueue()

    def add_window(self, name, title, procedure, size, *, secondary=False, register=True):
        if register:
            wc = gui.WNDCLASS()
            wc.hInstance, wc.lpszClassName = self.instance,name
            wc.lpfnWndProc = procedure
            wc.hCursor = gui.LoadCursor(0,con.IDC_ARROW)
            wc.hbrBackground = self.brushes['window']
            gui.RegisterClass(wc)
        style = con.WS_CAPTION | con.WS_SYSMENU
        if not secondary:
            style |= con.WS_MINIMIZEBOX
        width,height = size
        anchor = self.target[0] if self.target else self.picker
        monitor = api.MonitorFromWindow(anchor,2) if secondary and anchor else api.MonitorFromPoint((0,0),1)
        left,top,right,bottom = api.GetMonitorInfo(monitor)['Work']
        extended = (con.WS_EX_TOOLWINDOW|con.WS_EX_TOPMOST) if secondary else con.WS_EX_APPWINDOW
        hwnd = gui.CreateWindowEx(extended,
                                   name,title,style,left+(right-left-width)//2,top+(bottom-top-height)//2,
                                   width,height,0,0,self.instance,None)
        for attribute,value in ((20,1),(33,2),(34,api.RGB(49,56,69)),(35,api.RGB(13,15,20)),(36,api.RGB(*TEXT))):
            option = W.DWORD(value)
            dwmapi.DwmSetWindowAttribute(hwnd,attribute,C.byref(option),C.sizeof(option))
        return hwnd

    def control(self, parent, kind, label, position, *, ident=0, style=0, edge=0, font=None):
        if kind=='BUTTON':
            style = (style&~0xF)|con.BS_OWNERDRAW
        hwnd = gui.CreateWindowEx(edge,kind,label,con.WS_CHILD|con.WS_VISIBLE|style,
                                   *position,parent,ident,self.instance,None)
        gui.SendMessage(hwnd,con.WM_SETFONT,font or self.font,True)
        if kind in ('LISTBOX','EDIT','COMBOBOX'):
            uxtheme.SetWindowTheme(hwnd,'DarkMode_Explorer',None)
        return hwnd

    def note(self, kind, message):
        from datetime import datetime
        self.events.append(f"{datetime.now():%H:%M:%S}  {kind}   {message}")
        self.log_counter += 1

    def relabel(self):
        if self.backend:
            return
        self.connection_menu()
        if self.task_field:
            gui.SetWindowText(gui.GetDlgItem(self.picker,33),self.tr('当前任务','Current task'))
            gui.SetWindowText(gui.GetDlgItem(self.picker,25),self.tr('游戏配置','Profile'))
            gui.SetWindowText(gui.GetDlgItem(self.picker,26),self.tr('会话日志','Live log'))
            gui.SetWindowText(gui.GetDlgItem(self.picker,27),self.tr('设置','Settings'))
            gui.SendMessage(self.task_field,0x1501,1,self.tr('告诉 Lumine 你想做什么，或稍后在游戏中输入','Describe the task, or type it in game later'))
        for key, zh, en in ((31,'开始游戏','Play'),(32,'选择游戏窗口，或启动游戏后点击刷新。','Choose a game window, or launch a game and refresh.'),
                (11,'刷新','Refresh'),(15,'模型设置','Sampling'),(14,'暂停 / 恢复','Pause'),(13,'结束捕获','Stop'),
                (16,'模型','Models'),(12,'开始远程操作' if self.remote_config else '捕获所选窗口',
                 'Start remote' if self.remote_config else 'Capture window')):
            gui.SetWindowText(gui.GetDlgItem(self.picker,key),self.tr(zh,en))

        self.show_model()

    def show_model(self):
        if self.backend or not self.task_field:
            return
        if self.remote_config:
            text = self.tr('局域网  ·  已配对服务器','LAN  ·  Paired server')
        else:
            try:
                key = _load_release(install_root()).profile
                text = self.tr('本机  ·  ','Local  ·  ') + (key or 'MP3.5a')
                if not self.model_ready:
                    text += self.tr('  ·  尚未安装','  ·  Not installed')
            except (ValueError,OSError,KeyError):
                text = self.tr('请选择模型','Choose a model')
        gui.SetWindowText(gui.GetDlgItem(self.picker,35),text)

    def complete_setup(self):
        self.show_model()
        self.prefs['setup'] = True
        try:
            preferences.save(self.prefs)
        except OSError as error:
            self.report(str(error))

    def run(self):
        self.picker = self.add_window('Lumine2SPX.Picker',TITLE,self.picker_event,(720,570 if self.backend else 636))
        test = self.backend
        if test:
            gui.SetWindowText(self.picker,TITLE+' · BasicX 后端联调')
        self.control(self.picker,'STATIC','选择游戏窗口',(30,25,640,42),ident=31,font=self.heading)
        self.control(self.picker,'STATIC',(
            f'联调 · {test.backend} / {test.device} · 仅预览，不执行键鼠操作'
            if test else '本机运行或通过「连接」使用已配对的局域网服务器。'),(31,78,640,24),ident=32)
        self.listbox = self.control(self.picker,'LISTBOX','',(30,115,644,245 if test else 164),ident=10,
                                    style=con.LBS_NOTIFY|con.LBS_NOINTEGRALHEIGHT|con.WS_VSCROLL|con.WS_TABSTOP|
                                          con.LBS_OWNERDRAWFIXED|con.LBS_HASSTRINGS)
        gui.SendMessage(self.listbox,con.LB_SETITEMHEIGHT,0,51)
        if not test:
            for cmd,x in ((25,348),(26,459),(27,570)):
                self.control(self.picker,'BUTTON','',(x,24,104,38),ident=cmd,style=con.WS_TABSTOP)
            self.control(self.picker,'STATIC','',(31,296,215,24),ident=33)
            self.task_field = self.control(self.picker,'EDIT','',(31,325,642,38),ident=34,
                style=con.WS_TABSTOP|con.ES_AUTOHSCROLL)
            gui.SendMessage(self.task_field,con.EM_SETMARGINS,3,12|(12<<16))
            self.control(self.picker,'STATIC','',(31,466,642,24),ident=35,font=self.caption)
        self.control(self.picker,'BUTTON','刷新',(30,381,76,38),ident=11,style=con.WS_TABSTOP)
        self.control(self.picker,'BUTTON','选择图片' if test else '模型设置',(115,381,96,38),ident=15,style=con.WS_TABSTOP)
        self.toggle_button = self.control(self.picker,'BUTTON','暂停 / 恢复',(220,381,100,38),ident=14,style=con.WS_TABSTOP)
        self.stop_button = self.control(self.picker,'BUTTON','结束捕获',(329,381,98,38),ident=13,style=con.WS_TABSTOP)
        self.control(self.picker,'BUTTON','模型',(435,381,66,38),ident=16,style=con.WS_TABSTOP)
        self.attach_button = self.control(self.picker,'BUTTON','捕获所选窗口',(510,381,164,38),ident=12,
                                         style=con.BS_DEFPUSHBUTTON|con.WS_TABSTOP)
        self.status = self.control(self.picker,'STATIC','',(31,432,640,22),font=self.caption)
        self.control(self.picker,'STATIC','Powered by BasicX 1 UltraFast   ·   SPX 3',(31,473 if test else 521,365,19),font=self.caption)
        self.control(self.picker,'STATIC','Stellaria Studio',(474,473 if test else 521,200,19),style=con.SS_RIGHT,font=self.caption)
        if not user32.SetTimer(self.picker,1,80,None):
            raise RuntimeError('无法启动捕获状态计时器')
        self.refresh()
        self.model_ready = bool(test) or not (install_root()/'Assets'/MANIFEST).is_file()
        if not self.model_ready and self.prefs['setup']:
            try:
                previous = _load_release(install_root())
                self.model_ready = previous.model_path(_cache_root()/previous.directory).exists()
            except (OSError,ValueError,KeyError):
                pass
        self.report(self.tr('F10 暂停或恢复任务','F10 pauses or resumes capture') if self.model_ready
                    else self.tr('请先选择模型','Select a model to get started'))
        if test:
            gui.EnableWindow(self.toggle_button,False)
            gui.SetWindowText(self.stop_button,'取消联调')
            gui.SetWindowText(self.attach_button,'单帧联调')
            gui.SetWindowText(gui.GetDlgItem(self.picker,16),'详情')
            self.report(test.model.name+' · 可选择图片或捕获所选窗口的一帧')
        gui.ShowWindow(self.picker,con.SW_SHOWNORMAL)
        gui.SetFocus(self.listbox)
        if not test:
            self.relabel()
            if not self.prefs['setup']:
                self.panel_open('welcome')
            elif not self.model_ready:
                self.open_models()
        try:
            message = W.MSG()
            while (result := gui.GetMessage(None,0,0))[0] > 0:
                msg = result[1]
                self.dispatch(msg,message)
        finally:
            for object_id in (self.font,self.heading,self.caption,self.border,self.focus_border,*self.brushes.values()):
                gui.DeleteObject(object_id)

    def dispatch(self,msg,native_message):
        hwnd,message,wparam,lparam,when,point = msg[:6]
        native_message.hWnd,native_message.message = hwnd,message
        native_message.wParam,native_message.lParam = wparam,lparam
        native_message.time,native_message.pt = when,W.POINT(*point)
        if self.panel and user32.IsDialogMessageW(W.HWND(self.panel),C.byref(native_message)):
            return
        if self.models and user32.IsDialogMessageW(W.HWND(self.models),C.byref(native_message)):
            return
        if self.settings and user32.IsDialogMessageW(W.HWND(self.settings),C.byref(native_message)):
            return
        if message==con.WM_KEYDOWN and wparam==con.VK_RETURN and hwnd==self.listbox:
            self.attach()
            return
        if not self.models and not self.settings and user32.IsDialogMessageW(W.HWND(self.picker),C.byref(native_message)):
            return
        gui.TranslateMessage(msg)
        gui.DispatchMessage(msg)

    def report(self,text):
        gui.SetWindowText(self.status,text.replace('F10',f'F{self.prefs["pause"]}'))

    def refresh(self):
        old_index = gui.SendMessage(self.listbox,con.LB_GETCURSEL,0,0)
        previous = self.entries[old_index][:2] if 0<=old_index<len(getattr(self,'entries',())) else None
        recent = self.prefs['recent']
        self.entries = sorted(windows(),key=lambda x:recent.index(x[3].casefold())
                              if x[3].casefold() in recent else len(recent))
        gui.SendMessage(self.listbox,con.LB_RESETCONTENT,0,0)
        for _,_,name,process in self.entries:
            gui.SendMessage(self.listbox,con.LB_ADDSTRING,0,f'{name}    [{process}]')
        if self.entries:
            selected = next((i for i,row in enumerate(self.entries) if row[:2]==previous),0)
            gui.SendMessage(self.listbox,con.LB_SETCURSEL,selected,0)
        gui.EnableWindow(self.attach_button,bool(self.entries))
        gui.EnableWindow(self.stop_button,bool(self.session))
        gui.EnableWindow(self.toggle_button,bool(self.session) and not self.terminal)

    def draw_control(self, wp, lp):
        item = OwnerDraw.from_address(lp)
        box = item.rect.left,item.rect.top,item.rect.right,item.rect.bottom
        dc = item.dc
        saved = gui.SaveDC(dc)
        try:
            gui.SetBkMode(dc,con.TRANSPARENT)
            gui.FillRect(dc,box,self.brushes['window'])
            disabled = bool(item.state&4)
            selected = bool(item.state&1)
            focused = bool(item.state&16)
            primary = wp in (12,con.IDOK)
            if wp==10:
                if not 0<=item.item<len(getattr(self,'entries',())):
                    return 1
                _,_,name,process = self.entries[item.item]
                x,y,right,bottom = box
                gui.SelectObject(dc,self.brushes['selected' if selected else 'surface'])
                gui.SelectObject(dc,self.focus_border if selected else self.border)
                gui.RoundRect(dc,x,y+2,right-3,bottom-3,15,15)
                for value,font,top,color in ((name,self.font,8,TEXT),(process,self.caption,28,MUTED)):
                    gui.SelectObject(dc,font)
                    gui.SetTextColor(dc,api.RGB(*color))
                    gui.DrawText(dc,value,-1,(x+14,y+top,right-13,bottom),
                                 con.DT_SINGLELINE|con.DT_END_ELLIPSIS|con.DT_NOPREFIX)
            else:
                brush = ('disabled' if disabled else ('primary_down' if selected else 'primary') if primary
                         else ('hover' if selected else 'idle'))
                gui.SelectObject(dc,self.brushes[brush])
                gui.SelectObject(dc,self.focus_border if focused else self.border)
                gui.RoundRect(dc,*box,16,16)
                gui.SelectObject(dc,self.font)
                color = MUTED if disabled else (15,35,30) if primary else TEXT
                gui.SetTextColor(dc,api.RGB(*color))
                gui.DrawText(dc,gui.GetWindowText(item.window),-1,box,
                             con.DT_SINGLELINE|con.DT_CENTER|con.DT_VCENTER|con.DT_NOPREFIX)
            return 1
        finally:
            gui.RestoreDC(dc,saved)

    def control_color(self, message, dc):
        if message==con.WM_CTLCOLOREDIT:
            gui.SetTextColor(dc,api.RGB(*TEXT))
            gui.SetBkColor(dc,api.RGB(29,34,43))
            return self.brushes['idle']
        gui.SetTextColor(dc,api.RGB(*MUTED if message==con.WM_CTLCOLORSTATIC else TEXT))
        gui.SetBkColor(dc,api.RGB(13,15,20))
        return self.brushes['window']

    def apply_options(self, options):
        packet = Options(C.sizeof(Options),options.temperature,options.top_p,options.deadline_ms,options.thinking_ms,
                         options.observation_height,options.capture_cursor)
        return self.sdk.bx_live_set_options(self.session,C.byref(packet))==0

    def connection_menu(self):
        menu = gui.CreateMenu()
        connection = gui.CreatePopupMenu()
        for ident,zh,en in ((20,'本机推理','Local'),(21,'连接已配对的服务器…','Pair…'),
                (30,'检查并修复组件','Check and repair files'),(29,'本机单帧测试','Test local inference'),(22,'发现局域网服务器','Discover'),(24,'仅发送单帧预览…','Preview a frame…')):
            gui.AppendMenu(connection,con.MF_STRING,ident,self.tr(zh,en))
        gui.AppendMenu(menu,con.MF_POPUP,connection,self.tr('连接','Connection'))
        for ident,zh,en in ((25,'游戏配置','Profiles'),(16,'模型管理','Models'),(26,'性能与日志','Log'),
                (27,'显示与语言','Display'),(15,'采样','Sampling'),(28,'引导','Setup'),(23,'帮助','Help')):
            gui.AppendMenu(menu,con.MF_STRING,ident,self.tr(zh,en))
        previous = gui.GetMenu(self.picker)
        gui.SetMenu(self.picker,menu)
        if previous:
            gui.DestroyMenu(previous)
        gui.DrawMenuBar(self.picker)

    def network(self, operation):
        if self.models or self.session or self.remote_busy:
            self.report(self.tr('请先完成当前操作或结束捕获。','Finish setup or stop capture first.'))
            return
        if operation=='connect':
            try:
                name,_,_ = gui.GetOpenFileNameW(hwndOwner=self.picker,Title=self.tr('选择从服务器安全取得的 client.json','Choose the client.json from your server'),
                    Filter='BasicX client\0client.json\0\0',Flags=con.OFN_FILEMUSTEXIST|con.OFN_NOCHANGEDIR)
            except Exception as error:
                self.report(self.tr('未选择配对文件。','No pairing file selected.'))
                return
            config = Path(name)
            if config.name!='client.json':
                self.report(self.tr('请选择配对目录中的 client.json。','Select client.json from your pairing folder.'))
                return
        else:
            config = self.remote_config
        if operation=='frame':
            index = gui.SendMessage(self.listbox,con.LB_GETCURSEL,0,0)
            if not 0<=index<len(self.entries):
                return
            window,pid,name,_ = self.entries[index]
            if gui.MessageBox(self.picker,self.tr('将所选窗口的一帧图像发送给已配对的服务器？仅显示结果，不发送键鼠输入。','Send one frame to the paired server for preview? No keyboard or mouse input will be sent.'),
                              TITLE,con.MB_YESNO|con.MB_DEFBUTTON2)!=con.IDYES:
                return
        self.remote_busy = True
        self.report(self.tr('正在搜索…','Searching…') if operation=='discover' else self.tr('正在连接服务器…','Connecting…'))
        def work():
            import json
            import uuid
            from time import perf_counter
            client = None
            try:
                from .pair import connect
                if operation=='discover':
                    from basicx_workload.paired_service import discover
                    from socket import AF_INET
                    from ipaddress import IPv4Address
                    ips = {addr.address for group in psutil.net_if_addrs().values() for addr in group
                           if addr.family==AF_INET and IPv4Address(addr.address).is_private and
                           not IPv4Address(addr.address).is_loopback}
                    rows = set()
                    for ip in sorted(ips)[:8]:
                        try:
                            rows.update(f"{s['instance']}   {s['host']}:{s['port']}" for s in discover(ip,seconds=1.))
                        except (ValueError,OSError):
                            continue
                    self.remote_events.put(('discovered','\n'.join(sorted(rows)) or '未发现可用的服务。'))
                    return
                client = connect(config)
                t0 = perf_counter()
                health = client.reconnect()
                connected = perf_counter()
                if operation=='connect':
                    self.remote_events.put(('connected',(config,health,round((connected-t0)*1000))))
                    return
                import base64
                png,stamp = capture_png(window,pid)
                url = 'data:image/png;base64,'+base64.b64encode(png).decode()
                packet = dict(max_tokens=65,messages=[dict(role='system',content='Observe the frame.'),
                    dict(role='user',content=[dict(type='image_url',image_url=dict(url=url))])])
                sent = perf_counter()
                answer = client.submit('/v1/chat/completions',json.dumps(packet).encode(),identity=uuid.uuid4().hex)
                body = json.loads(answer.read())
                if answer.status!=200:
                    raise ValueError('服务暂不可用或繁忙，请重新提交新画面。')
                finished = perf_counter()
                service = float(body['_latency_ms'])
                network = max(0.,(finished-sent)*1000-service)
                status = self.tr('已过期','Expired') if (finished-stamp)*1000>self.options.deadline_ms else self.tr('仅预览','Preview only')
                info = f'服务含排队 {service:.0f} ms   ·   传输及编码 {network:.0f} ms   ·   {status}'
                self.remote_events.put(('frame',(info,body['choices'][0]['message']['content'][:500])))
            except Exception as error:
                self.remote_events.put(('error',str(error)[:128]))
            finally:
                if client:
                    client.close()
        Thread(target=work,daemon=True).start()

    def network_progress(self):
        try:
            kind,value = self.remote_events.get_nowait()
        except Empty:
            return
        while kind=='progress':
            try:
                kind,value = self.remote_events.get_nowait()
            except Empty:
                self.report(value)
                return
        self.remote_busy = False
        if kind in ('integrity','damaged'):
            gui.EnableWindow(self.stop_button,False)
            self.note('Runtime',value)
            self.report(value)
            if kind=='damaged' and gui.MessageBox(self.picker,value+self.tr(
                    '\n关闭客户端并从原版 0B02 ZIP 修复？','\nClose and repair from the original 0B02 ZIP?'),
                    TITLE,con.MB_YESNO|con.MB_DEFBUTTON2)==con.IDYES:
                import subprocess
                subprocess.Popen([str(install_root()/'Lumine 2 SPX Edition.exe'),'--repair'])
                gui.PostMessage(self.picker,con.WM_CLOSE,0,0)
            return
        if kind in ('verified','check_failed'):
            if kind=='check_failed':
                self.note('Error',value)
                value = maintenance.describe_failure(value,self.prefs['language']=='zh')
            gui.EnableWindow(self.stop_button,False)
            if kind=='verified':
                self.complete_setup()
                self.metrics = value
            title = (self.tr('单帧推理通过','Frame check passed') if kind=='verified'
                     else self.tr('单帧推理未通过','Frame check failed'))
            self.note(title,value)
            self.report(f'{title}  ·  {value}')
            return
        if kind in ('tested','test_error'):
            gui.EnableWindow(self.stop_button,False)
            self.report(value[0])
            gui.MessageBox(self.picker,value[1],value[0],con.MB_OK)
        elif kind=='connected':
            self.remote_config,health,ms = value
            self.complete_setup()
            gui.SetWindowText(self.attach_button,self.tr('开始远程操作','Start remote'))
            self.report(f"LAN   ·   {health['engine']}   ·   {health['max_len']:,} tokens   ·   {ms} ms")
        elif kind=='frame':
            self.report(value[0])
            gui.MessageBox(self.picker,value[1],value[0],con.MB_OK)
        elif kind=='discovered':
            self.report(self.tr('选择“连接已配对的服务器”并导入对应的 client.json。','Choose Pair and select the matching client.json.'))
            gui.MessageBox(self.picker,value,self.tr('局域网服务 · 发现结果尚未验证','LAN servers · Unverified discovery results'),con.MB_OK)
        else:
            self.report(self.tr('连接失败，未重放请求。','Connection failed. No replay. ')+value)


    def test_backend(self, *, file=False):
        if self.remote_busy or not self.backend:
            return
        test = self.backend
        if file:
            try:
                name,_,_ = gui.GetOpenFileNameW(hwndOwner=self.picker,Title='选择联调图片',
                    Filter='PNG / JPEG\0*.png;*.jpg;*.jpeg\0\0',Flags=con.OFN_FILEMUSTEXIST|con.OFN_NOCHANGEDIR)
            except Exception:
                return
            image = Path(name)
        else:
            index = gui.SendMessage(self.listbox,con.LB_GETCURSEL,0,0)
            if not 0<=index<len(self.entries):
                self.report('请选择目标窗口，或点击「选择图片」。')
                return
            window,pid,name,_ = self.entries[index]
            image = None
        details = (f'后端 {test.backend} · {test.device}\n模型 {test.model.name}\n'
                   f'输入 {name}\n提示词 {test.prompt[:300]}\n\n'
                   '将在当前账户权限下运行你信任的模块，读取一张图片或一帧窗口画面。仅显示输出。继续？')
        if gui.MessageBox(self.picker,details,'BasicX 后端联调',con.MB_YESNO|con.MB_DEFBUTTON2)!=con.IDYES:
            return
        self.remote_busy = True
        self.cancel_test.clear()
        gui.EnableWindow(self.stop_button,True)
        self.report('正在通过 BasicX 运行已注册的后端…')

        def work():
            from time import perf_counter
            try:
                started = perf_counter()
                row = test.run(image if image else capture_png(window,pid)[0],self.cancel_test)
                elapsed = perf_counter()-started
                count = sum(row['calls'].values())
                title = f'联调完成 · {test.backend} / {test.device} · 含加载 {elapsed:.2f} s'
                text = (f"算子调用 {count} · 输入 {row['input_rows']} · 生成 {test.steps}\n"
                        f"模块 {row['artifact']}\n\n{row['text'][:4000]}")
                print(title,text,flush=True)
                self.remote_events.put(('tested',(title,text)))
            except Exception as error:
                note = str(error)[:2048]
                print(note,flush=True)
                self.remote_events.put(('test_error',('联调已取消' if self.cancel_test.is_set() else '联调失败',note)))
        Thread(target=work,daemon=False).start()

    def attach(self):
        if self.backend:
            self.test_backend()
            return
        if self.remote_busy:
            return
        if self.models or (not self.remote_config and not self.model_ready):
            self.open_models()
            return
        index = gui.SendMessage(self.listbox,con.LB_GETCURSEL,0,0)
        if not 0<=index<len(self.entries):
            return
        hwnd,pid,name,_ = self.entries[index]
        try:
            verify_window(hwnd,pid)
        except RuntimeError as problem:
            self.report(str(problem))
            return
        try:
            task = preferences.profile_text(gui.GetWindowText(self.task_field))
        except ValueError as error:
            self.report(str(error))
            return
        if self.remote_config:
            if self.session:
                self.report(self.tr('请先结束上一次捕获。','Stop capture first.'))
                return
            notice = (f'允许对窗口「{name}」执行远程任务？\n\n'
                      '输入任务后会重置此配对的上下文，持续发送窗口画面、游戏配置和任务，并在本机执行返回的键鼠动作。'
                      '请仅选择可信应用，避免敏感内容。\n\nF10 暂停或恢复，失焦时停止输入。')
            notice = self.tr(notice,f'Allow remote control of “{name}”? Frames, profile and task will be sent to the paired server. Returned actions run locally. F10 pauses. Losing focus stops input.')
            if gui.MessageBox(self.picker,notice.replace('F10',f'F{self.prefs["pause"]}'),TITLE,con.MB_YESNO|con.MB_DEFBUTTON2)!=con.IDYES:
                return
            try:
                verify_window(hwnd,pid)
            except RuntimeError as problem:
                self.report(str(problem))
                return
        elif task:
            consent = self.tr(f'向「{name}」提交以下任务并允许键鼠操作？',f'Allow keyboard and mouse actions in “{name}” for this task?')
            if gui.MessageBox(self.picker,consent+'\n\n'+task[:320],TITLE,con.MB_YESNO|con.MB_DEFBUTTON2)!=con.IDYES:
                return
            try:
                verify_window(hwnd,pid)
            except RuntimeError as problem:
                self.report(str(problem))
                return
        self.detach()
        if gui.IsIconic(hwnd):
            gui.ShowWindow(hwnd,con.SW_RESTORE)
        result = (self.sdk.bx_live_open_paired(hwnd,str(self.remote_config),C.byref(self.session))
                  if self.remote_config else self.sdk.bx_live_open(hwnd,C.byref(self.session)))
        if result!=0:
            self.report(self.tr('无法连接所选窗口，请重新选择','Cannot attach. Select the window again.'))
            return
        self.target = hwnd,pid
        self.pending_task = task
        key = self.entries[index][3].casefold()
        self.prefs['recent'] = [key]+[v for v in self.prefs['recent'] if v!=key][:11]
        self.complete_setup()
        if not self.apply_options(self.options):
            self.detach()
            self.report(self.tr('无法初始化模型参数','Cannot apply model settings'))
            return
        self.hotkey = bool(user32.RegisterHotKey(self.picker,1,0x4000,con.VK_F1+self.prefs["pause"]-1))
        if not self.hotkey:
            self.detach()
            self.report(self.tr('无法注册 F10，请先更换暂停键。','F10 unavailable. Choose a different pause key.'))
            return
        self.log_shortcut = bool(user32.RegisterHotKey(self.picker,2,0x4000|con.MOD_CONTROL|con.MOD_SHIFT,ord('L')))
        if not self.log_shortcut:
            self.note('Log',self.tr('快捷键冲突，请在主界面打开日志','Shortcut busy. Use Live log from the main window.'))
        self.report(self.tr(f'正在捕获 {name}',f'Capturing {name}'))
        gui.EnableWindow(self.stop_button,True)
        gui.EnableWindow(self.toggle_button,True)
        gui.ShowWindow(self.picker,con.SW_MINIMIZE)
        try:
            gui.SetForegroundWindow(hwnd)
        except gui.error:
            pass

    def detach(self):
        self.generation += 1
        if self.log_shortcut:
            user32.UnregisterHotKey(self.picker,2)
            self.log_shortcut = False
        self.pending_task = ''
        if self.hotkey:
            user32.UnregisterHotKey(self.picker,1)
            self.hotkey = False
        if self.settings:
            gui.DestroyWindow(self.settings)
        if self.overlay:
            try:
                self.overlay.close()
            except RuntimeError as error:
                self.note('Overlay',str(error))
            self.overlay = None
        if self.session:
            self.sdk.bx_live_close(self.session)
            self.session = C.c_void_p()
        self.target,self.last_snapshot = None,None
        self.action_sequence = self.thinking_sequence = 0
        self.terminal = False
        self.enabled = True
        gui.EnableWindow(self.toggle_button,False)
        gui.EnableWindow(self.stop_button,False)

    def notify_prompt(self, generation, prompt):
        self.prompts.put((generation,prompt))
        gui.PostMessage(self.picker,PROMPT,0,0)

    def send(self):
        try:
            while True:
                generation,prompt = self.prompts.get_nowait()
                if generation!=self.generation or not self.session:
                    continue
                data = prompt.encode('utf-8')
                result = -2 if self.terminal else self.sdk.bx_live_prompt(self.session,data,len(data))
                if result!=0:
                    message = 'Prompt 最长 4096 个 UTF-8 字节' if result==-1 else '请回到窗口选择器重新捕获'
                    if self.overlay:
                        self.overlay.log('status',message)
                    self.report(message)
                elif self.overlay:
                    self.note('Task',prompt)
                    self.overlay.log('prompt',prompt)
                    self.overlay.publish(self.tr('已发送 · 等待模型','Sent · Waiting for model'))
        except Empty:
            pass

    def poll(self):
        if not self.session:
            return
        snapshot = Snapshot(C.sizeof(Snapshot))
        if self.sdk.bx_live_poll(self.session,C.byref(snapshot))!=0:
            return
        received = bytes(snapshot)
        if received==self.last_snapshot:
            return
        self.last_snapshot = received
        status,action,thinking = (value.decode('utf-8','replace') for value in
                                  (snapshot.status,snapshot.action,snapshot.thinking_detail or snapshot.thinking))
        if snapshot.phase==FAILED:
            self.note('Error',status)
            status = maintenance.describe_failure(status,self.prefs['language']=='zh')
        if snapshot.phase in (STOPPED,FAILED):
            self.terminal = True
            if self.hotkey:
                user32.UnregisterHotKey(self.picker,1)
                self.hotkey = False
            gui.EnableWindow(self.toggle_button,False)
            if self.overlay and snapshot.phase==FAILED and gui.IsWindow(self.target[0]):
                self.overlay.update_thinking('')
                self.overlay.log('status',status)
                self.overlay.publish(self.tr('会话中止 · 可重新捕获','Session stopped · Start a new capture'))
            else:
                self.detach()
                gui.ShowWindow(self.picker,con.SW_RESTORE)
            self.report(status)
            return
        if snapshot.ready and self.overlay is None:
            generation = self.generation
            self.overlay = WindowOutputOverlay(self.target[0],f'{TITLE} · 会话',position='bottom-left',
                                               on_submit=lambda prompt:self.notify_prompt(generation,prompt),
                                               on_settings=lambda:gui.PostMessage(self.picker,SETTINGS,generation,0),
                                               language=self.prefs['language'],opacity=self.prefs['opacity'],scale=self.prefs['scale'],
                                               transcript=True,exclude_desktop_capture=not self.record_overlay)
            if self.pending_task:
                task,self.pending_task = self.pending_task,''
                gui.SetWindowText(self.task_field,'')
                self.notify_prompt(generation,task)
        if self.overlay:
            if not self.enabled:
                status = f'已暂停 · {status}' if not status.startswith('已暂停') else status
            if snapshot.action_sequence!=self.action_sequence:
                self.action_sequence = snapshot.action_sequence
                self.note('Action',action)
                self.overlay.log('action',action)
            if snapshot.thinking_sequence!=self.thinking_sequence:
                self.thinking_sequence = snapshot.thinking_sequence
                if snapshot.thinking_state==THINKING_COMPLETE:
                    self.note('Thinking',thinking)
                self.overlay.update_thinking(thinking,streaming=snapshot.thinking_state==THINKING_STREAMING,
                    completed=snapshot.thinking_state==THINKING_COMPLETE,tokens=snapshot.thinking_tokens)
            metrics = []
            if snapshot.context_capacity:
                metrics.append(self.tr('上下文 ','Context ')+f'{snapshot.context_tokens:,} / {snapshot.context_capacity:,}')
            if snapshot.inference_ms:
                metrics.append(self.tr('推理 ','Inference ')+f'{snapshot.inference_ms:.0f} ms')
            if snapshot.input_ms:
                metrics.append(self.tr('输入 ','Input ')+f'{snapshot.input_ms:.0f} ms')
            self.metrics = '   ·   '.join(metrics)
            self.overlay.show_telemetry(self.metrics)
            self.overlay.publish(status.replace('F10',f'F{self.prefs["pause"]}'))
        self.report(status)

    def toggle(self):
        if not self.session or self.terminal:
            return
        if self.sdk.bx_live_set_enabled(self.session,int(not self.enabled))==0:
            self.enabled = not self.enabled
            gui.SetWindowText(self.toggle_button,self.tr('暂停','Pause') if self.enabled else self.tr('恢复','Resume'))
            message = self.tr('已恢复 · 等待新画面或 Prompt','Resumed · Waiting for a frame or task') if self.enabled else self.tr('已暂停 · F10 恢复','Paused · F10 to resume')
            if self.overlay:
                self.overlay.publish(message.replace('F10',f'F{self.prefs["pause"]}'))
            self.report(message)

    def picker_event(self, hwnd, message, wp, lp):
        if message==con.WM_COMMAND:
            control, code = wp&0xFFFF,(wp>>16)&0xFFFF
            if self.backend:
                if control==11:
                    self.refresh()
                    gui.EnableWindow(self.stop_button,self.remote_busy)
                elif control==12 or (control==10 and code==con.LBN_DBLCLK):
                    self.attach()
                elif control==13:
                    self.cancel_test.set()
                elif control==15:
                    self.test_backend(file=True)
                elif control==16:
                    test = self.backend
                    gui.MessageBox(hwnd,f'{test.model}\n{test.backend} / {test.device}\n'
                        f'{test.budget} MiB · 上下文 {test.context} · 输出 {test.steps}\n'
                        +'\n'.join(test.trust),'本次联调配置',con.MB_OK)
                return 0
            if control==30:
                self.verify_installation()
            elif control==29:
                self.verify_local()
            elif control in (25,26,27,28):
                self.panel_open({25:'profile',26:'log',27:'options',28:'welcome'}[control])
            elif control==20 and self.session:
                self.report('请先结束当前捕获。')
            elif control==20 and not self.remote_busy:
                self.remote_config = None
                self.show_model()
                gui.SetWindowText(self.attach_button,self.tr('捕获所选窗口','Capture window'))
                self.report(self.tr('本机推理','Local mode'))
                if not self.model_ready:
                    self.open_models()
            elif control==21:
                self.network('connect')
            elif control==22:
                self.network('discover')
            elif control==24:
                if self.remote_config:
                    self.network('frame')
                else:
                    self.report(self.tr('请先连接已配对的服务器。','Connect to a paired server first.'))
            elif control==23:
                text = self.tr('F10 暂停或恢复。远程操作会发送所选窗口画面与游戏配置并执行返回的动作。单帧预览只显示结果。',
                               'F10 pauses or resumes. Remote control sends frames and profile hints and executes returned actions. Preview does not act.')
                gui.MessageBox(hwnd,text.replace('F10',f'F{self.prefs["pause"]}'),TITLE,con.MB_OK)
            elif control==11:
                self.refresh()
            elif control==12 or (control==10 and code==con.LBN_DBLCLK):
                self.attach()
            elif control==13 and self.remote_busy:
                self.cancel_test.set()
            elif control==13:
                self.detach()
                self.report(self.tr('已结束捕获','Capture stopped'))
            elif control==14:
                self.toggle()
            elif control==16:
                self.open_models()
            elif control==15:
                self.open_settings()
        elif message==con.WM_DRAWITEM:
            return self.draw_control(wp,lp)
        elif message in (con.WM_CTLCOLORSTATIC,con.WM_CTLCOLORLISTBOX,con.WM_CTLCOLOREDIT):
            return self.control_color(message,wp)
        elif message==con.WM_TIMER and wp==1:
            self.panel_poll()
            self.network_progress()
            self.model_progress()
            try:
                if self.overlay and self.overlay.failure:
                    raise RuntimeError(str(self.overlay.failure))
                self.poll()
            except (RuntimeError,gui.error) as problem:
                self.note('Capture',str(problem))
                self.detach()
                gui.ShowWindow(self.picker,con.SW_RESTORE)
                self.report(self.tr('捕获已停止。请切换无边框模式后重试，详情见会话日志。',
                    'Capture stopped. Try borderless mode. See Live log for details.'))
        elif message==con.WM_HOTKEY and wp==2 and self.log_shortcut:
            if self.panel and self.page=='log':
                gui.DestroyWindow(self.panel)
            else:
                self.panel_open('log')
        elif message==con.WM_HOTKEY and wp==1:
            self.toggle()
        elif message==PROMPT:
            self.send()
        elif message==SETTINGS and wp==self.generation and self.session:
            self.open_settings()
        elif message==con.WM_CLOSE:
            if self.models:
                gui.SendMessage(self.models,con.WM_CLOSE,0,0)
                if self.models:
                    return 0
            if self.panel:
                gui.DestroyWindow(self.panel)
            self.cancel_test.set()
            user32.KillTimer(hwnd,1)
            self.detach()
            gui.DestroyWindow(hwnd)
        elif message==con.WM_DESTROY:
            gui.PostQuitMessage(0)
        else:
            return gui.DefWindowProc(hwnd,message,wp,lp)
        return 0

    def open_models(self):
        if self.remote_busy:
            self.report(self.tr('请等待当前局域网请求结束。','Wait for the current request to finish.'))
            return
        if self.session:
            self.report(self.tr('请先结束当前捕获，再切换模型。','Stop capture before changing models.'))
            return
        if self.models:
            gui.SetForegroundWindow(self.models)
            return
        self.models = self.add_window('Lumine2SPX.Models',TITLE+' · '+self.tr('选择模型','Models'),self.model_event,
                                      (556,358),secondary=True,register=not self.models_registered)
        self.models_registered = True
        self.control(self.models,'STATIC',self.tr('选择模型','Choose a model'),(24,15,480,42),font=self.heading)
        self.device_label = self.control(self.models,'STATIC',self.tr('正在检测设备…','Checking device…'),(25,68,484,27))
        self.model_field = self.control(self.models,'COMBOBOX','',(24,108,488,168),ident=19,
                                        style=con.CBS_DROPDOWNLIST|con.WS_TABSTOP|con.WS_VSCROLL)
        self.progress = self.control(self.models,'STATIC','',(25,159,484,74),font=self.caption)
        self.folder = self.control(self.models,'BUTTON',self.tr('打开目录','Folder'),(24,247,115,38),ident=20,style=con.WS_TABSTOP)
        self.cached_folder = None
        gui.EnableWindow(self.folder,False)
        self.import_button = self.control(self.models,'BUTTON',self.tr('导入 SPX','Import SPX'),(146,247,108,38),
                                          ident=41,style=con.WS_TABSTOP)
        gui.EnableWindow(self.import_button,False)
        self.control(self.models,'BUTTON',self.tr('取消','Cancel'),(262,247,88,38),ident=con.IDCANCEL,style=con.WS_TABSTOP)
        self.download = self.control(self.models,'BUTTON',self.tr('下载并使用','Install'),(362,247,150,38),
                                     ident=con.IDOK,style=con.BS_DEFPUSHBUTTON|con.WS_TABSTOP)
        gui.EnableWindow(self.download,False)
        gui.EnableWindow(self.picker,False)
        gui.ShowWindow(self.models,con.SW_SHOWNORMAL)
        gui.SetFocus(self.model_field)
        self.model_jobs = SimpleQueue()
        self.model_options = []
        self.cancel_download = None
        queue = self.model_jobs

        def detect():
            try:
                device = probe_device()
                queue.put(('choices',(device,download_options(install_root(),device,paired=bool(self.remote_config)))))
            except Exception as problem:
                queue.put(('failure',str(problem)))

        Thread(target=detect,daemon=True).start()

    def model_selection(self):
        gui.EnableWindow(self.folder,False)
        index = gui.SendMessage(self.model_field,con.CB_GETCURSEL,0,0)
        option = self.model_options[index] if 0<=index<len(self.model_options) else None
        self.cached_folder = option.folder if option else None
        gui.EnableWindow(self.folder,self.cached_folder is not None and self.cancel_download is None)
        gui.EnableWindow(self.import_button,self.cancel_download is None)
        gui.EnableWindow(self.download,option is not None and self.cancel_download is None)
        gui.SetWindowText(self.download,self.tr('下载并使用','Install') if option and option.local else self.tr('仅下载','Download'))
        gui.SetWindowText(self.progress,self.tr(option.detail,'The local model will be verified before use.' if option.local else
                          'Download only. The active model will stay unchanged.') if option else self.tr('请先选择模型','Choose a model'))
        return option

    def verify_installation(self):
        if self.session or self.remote_busy or self.models:
            self.report(self.tr('请先结束当前任务','Stop the current task first'))
            return
        self.cancel_test.clear()
        self.remote_busy = True
        gui.EnableWindow(self.stop_button,True)
        self.report(self.tr('正在核对发行文件…','Verifying package…'))
        def check():
            try:
                bad = maintenance.inspect_files(install_root(),self.cancel_test.is_set)
                if bad:
                    self.remote_events.put(('damaged',self.tr('缺少或损坏 ','Missing or corrupt ')+', '.join(bad[:4])))
                    return
                if self.model_ready and not self.remote_config and probe_device()[1].startswith('cuda'):
                    from .runtime_store import ensure_gpu_runtime, ensure_triton
                    def progress(value):
                        self.remote_events.put(('progress',value))
                    ensure_gpu_runtime(install_root(),progress,self.cancel_test.is_set,verify=True)
                    ensure_triton(install_root(),progress,self.cancel_test.is_set,verify=True)
                self.remote_events.put(('integrity',self.tr('发行文件校验通过','Package verified')))
            except Exception as problem:
                self.remote_events.put(('check_failed',str(problem)))
        Thread(target=check,daemon=True).start()

    def verify_local(self):
        if self.remote_busy or self.session or not self.model_ready or self.remote_config:
            return
        self.remote_busy = True
        self.cancel_test.clear()
        gui.EnableWindow(self.stop_button,True)
        self.report(self.tr('正在配置依赖并运行单帧推理，不会发送按键。','Checking runtime and one frame without game input.'))
        def probe():
            try:
                from .inference_server import entry
                from .runtime_store import ensure_gpu_runtime, ensure_triton
                def progress(value):
                    self.remote_events.put(('progress',value))
                progress(self.tr('正在校验安装文件…','Checking installed files…'))
                if (install_root()/'recovery.json').exists():
                    bad = maintenance.inspect_files(install_root(),self.cancel_test.is_set)
                    if bad:
                        self.remote_events.put(('damaged',self.tr('缺少或损坏 ','Missing or corrupt ')+', '.join(bad[:4])))
                        return
                ensure_gpu_runtime(install_root(),progress,self.cancel_test.is_set,verify=True)
                ensure_triton(install_root(),progress,self.cancel_test.is_set,verify=True)
                receipt = entry([],desktop_test=(lambda msg:self.remote_events.put(('progress',msg)),self.cancel_test.is_set))
                if not receipt:
                    raise RuntimeError(self.tr('测试已取消','Check cancelled'))
                rate = 1000*receipt['completion_tokens']/receipt['model_ms']
                detail = f"720p  ·  {receipt['model_ms']:.0f} ms  ·  {receipt['completion_tokens']} tokens  ·  {rate:.1f} tok/s (frame)"
                self.remote_events.put(('verified',detail))
            except (Exception,SystemExit) as problem:
                self.remote_events.put(('check_failed',str(problem)))
        Thread(target=probe,daemon=True).start()

    def model_progress(self):
        while self.models and not self.model_jobs.empty():
            kind,data = self.model_jobs.get_nowait()
            if kind=='choices':
                self.device,self.model_options = data
                gui.SetWindowText(self.device_label,self.device[0])
                recommended = 0
                for i,option in enumerate(self.model_options):
                    if option.recommended and not any(row.active for row in self.model_options):
                        recommended = i
                    prefix = self.tr('推荐下载  ·  ','Recommended  ·  ') if option.recommended else ''
                    mode = self.tr('本机可用','Local') if option.local else self.tr('仅下载','Download only')
                    if option.active:
                        recommended = i
                        prefix = self.tr('本机已选  ·  ','Selected  ·  ')
                    elif option.folder:
                        prefix += self.tr('已缓存  ·  ','Cached  ·  ')
                    label = self.tr(LABELS[option.key],{'official':'Official','MP3.5a':'MP3.5a'}.get(option.key,LABELS[option.key]))
                    item = f'{prefix}{label}    {option.size}    {mode}'
                    gui.SendMessage(self.model_field,con.CB_ADDSTRING,0,item)
                gui.SendMessage(self.model_field,con.CB_SETCURSEL,recommended,0)
                self.model_selection()
            elif kind=='progress':
                gui.SetWindowText(self.progress,data)
            elif kind=='failure':
                self.cancel_download = None
                gui.EnableWindow(self.model_field,True)
                self.model_selection()
                gui.SetWindowText(self.progress,data)
            elif kind=='cached':
                self.cancel_download = None
                gui.EnableWindow(self.model_field,True)
                self.model_selection()
                key,path = data
                self.cached_folder = path.parent if path.is_file() else path
                gui.EnableWindow(self.folder,True)
                gui.SetWindowText(self.progress,self.tr(f'{LABELS[key]} 已校验并保存，未切换本机模型。\n{path}',
                                                            f'{LABELS[key]} verified and cached. Active model unchanged.\n{path}'))
            elif kind=='ready':
                self.cancel_download = None
                self.model_ready = True
                self.show_model()
                self.report(self.tr(f'{LABELS[data]} 已就绪  ·  F10 暂停或恢复任务',
                                    f'{LABELS[data]} ready  ·  F10 pauses or resumes capture'))
                gui.DestroyWindow(self.models)
                self.verify_local()

    def model_event(self, hwnd, message, wp, lp):
        if message==con.WM_DRAWITEM:
            return self.draw_control(wp,lp)
        if message in (con.WM_CTLCOLORSTATIC,con.WM_CTLCOLORLISTBOX,con.WM_CTLCOLOREDIT):
            return self.control_color(message,wp)
        if message==con.WM_COMMAND and wp&0xffff==20 and self.cached_folder:
            import os
            try:
                os.startfile(str(self.cached_folder))
            except OSError as error:
                gui.SetWindowText(self.progress,str(error))
        elif message==con.WM_COMMAND and wp&0xffff==19 and wp>>16==con.CBN_SELCHANGE:
            self.model_selection()
        elif message==con.WM_COMMAND and wp&0xffff in (41,con.IDOK):
            if self.cancel_download:
                return 0
            option = self.model_selection()
            if option is None:
                return 0
            source = None
            if wp&0xffff==41:
                try:
                    source = gui.GetOpenFileNameW(hwndOwner=self.models,Filter='SPX\0*.spx\0\0',
                        Flags=con.OFN_FILEMUSTEXIST|con.OFN_NOCHANGEDIR)[0]
                except gui.error:
                    return 0
            gui.EnableWindow(self.import_button,False)
            gui.EnableWindow(self.folder,False)
            stop = self.cancel_download = Event()
            queue = self.model_jobs
            gui.EnableWindow(self.download,False)
            gui.EnableWindow(self.model_field,False)
            gui.SetWindowText(self.progress,self.tr('正在检查本地文件…','Checking local files…'))

            def download():
                try:
                    def progress(text):
                        queue.put(('progress',text))
                    if source:
                        key,path,active = import_model(install_root(),source,self.device,progress,
                                                      stop.is_set,paired=bool(self.remote_config))
                        queue.put(('ready',key) if active else ('cached',(key,path)))
                    elif option.local:
                        install_choice(install_root(),option.key,self.device,progress,stop.is_set)
                        queue.put(('ready',option.key))
                    else:
                        path = download_choice(install_root(),option.key,progress,stop.is_set)
                        queue.put(('cached',(option.key,path)))
                except Exception as problem:
                    queue.put(('failure',str(problem)))

            Thread(target=download,daemon=True).start()
        elif message==con.WM_CLOSE or message==con.WM_COMMAND and wp&0xffff==con.IDCANCEL:
            if self.cancel_download:
                self.cancel_download.set()
                gui.SetWindowText(self.progress,self.tr('正在停止下载…','Stopping download…'))
            else:
                gui.DestroyWindow(hwnd)
        elif message==con.WM_DESTROY:
            self.models = None
            if gui.IsWindow(self.picker):
                gui.EnableWindow(self.picker,True)
                try:
                    gui.SetForegroundWindow(self.picker)
                except gui.error:
                    pass
        else:
            return gui.DefWindowProc(hwnd,message,wp,lp)
        return 0


    def open_settings(self):
        if self.settings:
            try:
                gui.SetForegroundWindow(self.settings)
            except gui.error:
                pass
            return
        self.settings = self.add_window('Lumine2SPX.Settings',TITLE+' · '+self.tr('设置','Settings'),self.settings_event,(470,484),
                                        secondary=True,register=not self.settings_registered)
        self.settings_registered = True
        self.control(self.settings,'STATIC',self.tr('模型设置','Sampling'),(25,17,370,42),font=self.heading)
        self.fields = []
        for index,(key,label) in enumerate(LiveSettings.fields):
            top = 72+41*index
            self.control(self.settings,'STATIC',self.tr(label,key.replace('_',' ').title()),(24,top+4,189,25))
            self.fields.append(self.control(self.settings,'EDIT',f'{getattr(self.options,key):g}',(219,top,149,27),
                                            style=con.WS_TABSTOP|con.ES_AUTOHSCROLL))
        self.resolution = self.settings_choice(self.tr('观察分辨率','Resolution'),248,(self.tr('发布默认','Default'),'360p','720p'),
                                               OBSERVATION_HEIGHTS.index(self.options.observation_height))
        self.cursor = self.settings_choice(self.tr('光标捕获','Capture cursor'),290,self.tr(('隐藏','显示'),('Hide','Show')),int(self.options.capture_cursor))
        self.settings_info = self.control(self.settings,'STATIC',self.tr('分辨率和光标设置在新会话启动时应用。','Resolution and cursor changes apply next session.'),
                                          (24,340,410,44),font=self.caption)
        self.control(self.settings,'BUTTON',self.tr('关闭','Close'),(230,392,84,36),ident=con.IDCANCEL,style=con.WS_TABSTOP)
        self.control(self.settings,'BUTTON',self.tr('应用','Apply'),(326,392,96,36),ident=con.IDOK,style=con.BS_DEFPUSHBUTTON|con.WS_TABSTOP)
        gui.ShowWindow(self.settings,con.SW_SHOWNORMAL)
        try:
            gui.SetForegroundWindow(self.settings)
            gui.SetFocus(self.fields[0])
        except gui.error:
            pass

    def settings_choice(self, label, top, choices, selected):
        self.control(self.settings,'STATIC',label,(24,top+4,189,25))
        field = self.control(self.settings,'COMBOBOX','',(219,top,149,118),
                             style=con.CBS_DROPDOWNLIST|con.WS_TABSTOP|con.WS_VSCROLL)
        for choice in choices:
            gui.SendMessage(field,con.CB_ADDSTRING,0,choice)
        gui.SendMessage(field,con.CB_SETCURSEL,selected,0)
        return field

    def settings_event(self, hwnd, message, wp, lp):
        if message==con.WM_DRAWITEM:
            return self.draw_control(wp,lp)
        if message in (con.WM_CTLCOLOREDIT,con.WM_CTLCOLORSTATIC):
            return self.control_color(message,wp)
        if message==con.WM_COMMAND and wp&0xFFFF==con.IDOK:
            try:
                resolution = gui.SendMessage(self.resolution,con.CB_GETCURSEL,0,0)
                cursor = gui.SendMessage(self.cursor,con.CB_GETCURSEL,0,0)
                if resolution<0 or cursor<0:
                    raise ValueError('Incomplete observation settings')
                candidate = LiveSettings(*(float(gui.GetWindowText(field)) for field in self.fields),
                                         OBSERVATION_HEIGHTS[resolution],bool(cursor))
            except ValueError:
                gui.SetWindowText(self.settings_info,self.tr('请检查温度、Top-p 及毫秒预算的取值。','Check temperature, top-p and time budgets.'))
                return 0
            active = bool(self.session) and not self.terminal
            if not active or self.apply_options(candidate):
                capture_changed = ((self.options.observation_height,self.options.capture_cursor)!=
                                   (candidate.observation_height,candidate.capture_cursor))
                from dataclasses import asdict
                self.options = candidate
                self.prefs['sampling'] = asdict(candidate)
                try:
                    preferences.save(self.prefs)
                except OSError:
                    gui.SetWindowText(self.settings_info,self.tr('已应用，但未能保存到磁盘。','Applied for this session. Could not save to disk.'))
                    return 0
                if active and capture_changed:
                    message = self.tr('采样已更新。重新捕获后应用分辨率与光标设置。','Saved. Restart capture for resolution and cursor changes.')
                else:
                    message = self.tr('已保存并应用到当前会话。','Saved and applied.') if active else self.tr('已保存模型设置。','Settings saved.')
                gui.SetWindowText(self.settings_info,message)
            else:
                gui.SetWindowText(self.settings_info,self.tr('当前会话无法应用设置，请重新捕获。','Restart capture to change settings.'))
        elif message==con.WM_CLOSE or (message==con.WM_COMMAND and wp&0xFFFF==con.IDCANCEL):
            gui.DestroyWindow(hwnd)
            if self.target and gui.IsWindow(self.target[0]):
                try:
                    gui.SetForegroundWindow(self.target[0])
                except gui.error:
                    pass
        elif message==con.WM_DESTROY:
            self.settings = None
        else:
            return gui.DefWindowProc(hwnd,message,wp,lp)
        return 0


def backend_entry():
    import sys
    from .backend_test import BackendTest
    try:
        test = BackendTest.parse(sys.argv[1:])
    except (OSError,ValueError) as error:
        raise SystemExit(str(error)) from None
    entry(backend=test)


def entry(*, backend=None):
    user32.SetProcessDpiAwarenessContext(C.c_void_p(-4))
    try:
        Desktop(backend=backend).run()
    except Exception as problem:
        location = Path(os.environ.get('LOCALAPPDATA',''))/'Stellaria'/'Lumine2 SPX Edition'
        location.mkdir(parents=True,exist_ok=True)
        (location/'desktop-error.log').write_text(traceback.format_exc(),encoding='utf-8')
        gui.MessageBox(0,f'软件无法启动。\n{problem}',TITLE,con.MB_OK|con.MB_ICONERROR)
        raise
