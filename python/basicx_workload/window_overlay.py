"""Show output and task input on a surface outside the captured client window."""

import ctypes as C
from ctypes import wintypes as W
from collections import deque
from threading import Event, Lock, Thread
from time import perf_counter
from uuid import uuid4


def side_panel_rect(client, work):
    left,top,right,bottom = client
    work_left,work_top,work_right,work_bottom = work
    width,height = right-left,bottom-top
    if width<480 or height<240:
        return None
    panel_width = min(420,max(270,width//4))
    panel_height = min(300,height-24,work_bottom-work_top-16)
    y = min(max(top+56,work_top+8),work_bottom-panel_height-8)
    if work_right-right>=panel_width+12:
        x = right+8
    elif left-work_left>=panel_width+12:
        x = left-panel_width-8
    else:
        x = min(right,work_right)-panel_width-12
    return x,y,panel_width,panel_height


def bottom_left_panel_rect(client, *, transcript=False, work=None):
    left,top,right,bottom = client
    if work is not None:
        left,top = max(left,work[0]),max(top,work[1])
        right,bottom = min(right,work[2]),min(bottom,work[3])
    width,height = right-left,bottom-top
    if width<320 or height<320:
        return None
    panel_width = min(560 if transcript else 470,max(300,width//3))
    panel_height = (min(392,max(296,height*37//100)) if transcript else min(248,max(196,height//3)))
    return left+10,bottom-panel_height-10,panel_width,panel_height


class OwnerDraw(C.Structure):
    _fields_ = [('kind',W.UINT),('control',W.UINT),('item',W.UINT),('action',W.UINT),
                ('state',W.UINT),('window',W.HWND),('dc',W.HDC),('rect',W.RECT),('data',C.c_size_t)]


class WindowOutputOverlay:
    def __init__(self, target, title='Lumine 2 · BasicX', *, position='bottom-left', on_submit=None, settings=None,
                 on_settings=None, transcript=False, exclude_desktop_capture=True, opacity=None, scale=100, language='zh'):
        self.target, self.title = target, title
        self.language = language
        if position not in ('side','bottom-left'):
            raise ValueError('Unknown model overlay position')
        self.position = position
        self.hidden = self.folded = False
        self.opacity = opacity
        self.scale = scale
        self.offset = (0,0)
        self.on_submit = on_submit
        self.settings = settings
        self.on_settings = on_settings
        self.transcript = deque(maxlen=80) if transcript else None
        self.thinking_preview = None
        self.telemetry = ''
        self.ready, self.stop, self.changed = Event(), Event(), Event()
        self.lock = Lock()
        self.output = ('正在准备模型', '', '')
        self.content_changed = 0.
        self.actual_rect = None
        self.input_rect = None
        self.painted_frames = 0
        self.submissions = 0
        self.settings_submissions = 0
        self.capture_excluded = False
        self.exclude_desktop_capture = exclude_desktop_capture
        self.log_click_through = False
        self.task_shortcut = False
        self.failure = None
        self.thread = Thread(target=self._message_loop, name='BasicX output overlay', daemon=True)
        self.thread.start()
        if not self.ready.wait(3) or self.failure is not None:
            self.close()
            raise RuntimeError('Could not start the model output overlay') from self.failure

    def toggle_panel(self, *, fold=False):
        with self.lock:
            if fold:
                self.folded = not self.folded
                self.hidden = False
            else:
                self.hidden = not self.hidden
        self.changed.set()

    def publish(self, status, output=None, *, thinking=None):
        if self.failure is not None:
            raise RuntimeError('Model output overlay failed') from self.failure
        status = ' '.join(status.split())[:100]
        with self.lock:
            previous_action,previous_thought = self.output[1:]
            action = previous_action if output is None else '\n'.join(' '.join(line.split()) for line in output.splitlines())[:640]
            thought = previous_thought if thinking is None else '\n'.join(' '.join(line.split()) for line in thinking.splitlines())[:640]
            if (action,thought)!=(previous_action,previous_thought):
                self.content_changed = perf_counter()
            self.output = status, action, thought
        self.changed.set()

    def log(self, kind, value):
        if self.transcript is None or not value.strip():
            return
        value = '\n'.join(' '.join(line.split()) for line in value.strip().splitlines())[:1500]
        with self.lock:
            self.transcript.append((kind,value))
        self.changed.set()

    def update_thinking(self, value, *, streaming=False, completed=False, tokens=0):
        if self.transcript is None:
            return
        with self.lock:
            self.thinking_preview = (value,tokens) if streaming else None
            if completed and value.strip():
                self.transcript.append(('thinking',value.strip()))
        self.changed.set()

    def show_telemetry(self, text):
        with self.lock:
            if text==self.telemetry:
                return
            self.telemetry = text
        self.changed.set()

    def close(self):
        self.stop.set()
        self.changed.set()
        self.thread.join(3)
        if self.thread.is_alive():
            raise RuntimeError('Model output overlay did not close')

    def receipt(self):
        with self.lock:
            return dict(position=self.position,screen_rect=self.actual_rect,paints=self.painted_frames,
                        task_input=self.on_submit is not None,task_submissions=self.submissions,
                        task_input_rect=self.input_rect,
                        settings_panel=self.settings is not None or self.on_settings is not None,
                        settings_submissions=self.settings_submissions,
                        task_shortcut='Ctrl+Shift+Enter' if self.task_shortcut else None,
                        display_affinity_excluded=self.capture_excluded,window_scoped_capture=True,
                        log_click_through=self.log_click_through)

    def _message_loop(self):
        def tr(zh,en):
            return zh if self.language=='zh' else en

        import win32api as api
        import win32con as con
        import win32gui as gui

        user32 = C.WinDLL('user32', use_last_error=True)
        user32.GetDpiForWindow.argtypes = (W.HWND,)
        user32.SetThreadDpiAwarenessContext.argtypes = [C.c_void_p]
        user32.SetThreadDpiAwarenessContext.restype = C.c_void_p
        user32.SetWindowDisplayAffinity.argtypes = [W.HWND, W.DWORD]
        user32.SetWindowDisplayAffinity.restype = W.BOOL
        user32.RegisterHotKey.argtypes = [W.HWND,C.c_int,W.UINT,W.UINT]
        user32.UnregisterHotKey.argtypes = [W.HWND,C.c_int]
        user32.GetWindow.argtypes = [W.HWND,W.UINT]
        user32.GetWindow.restype = W.HWND
        user32.DrawTextW.argtypes = [W.HDC,C.c_wchar_p,C.c_int,C.POINTER(W.RECT),W.UINT]
        user32.DrawTextW.restype = C.c_int
        gdi32 = C.WinDLL('gdi32')
        gdi32.IntersectClipRect.argtypes = [W.HDC,C.c_int,C.c_int,C.c_int,C.c_int]
        comctl = C.WinDLL('comctl32', use_last_error=True)
        subclass_type = C.WINFUNCTYPE(C.c_ssize_t,W.HWND,W.UINT,W.WPARAM,W.LPARAM,C.c_size_t,C.c_size_t)
        comctl.SetWindowSubclass.argtypes = [W.HWND,subclass_type,C.c_size_t,C.c_size_t]
        comctl.SetWindowSubclass.restype = W.BOOL
        comctl.DefSubclassProc.argtypes = [W.HWND,W.UINT,W.WPARAM,W.LPARAM]
        comctl.DefSubclassProc.restype = C.c_ssize_t
        task_button = 1001
        settings_button = 1003
        task_hotkey = 1
        previous = user32.SetThreadDpiAwarenessContext(C.c_void_p(-4))
        background = card = edit_brush = send_brush = send_pressed = line = None
        heading_font = body_font = window = composer = edit = button = preferences = None
        split = self.transcript is not None and self.on_submit is not None and self.on_settings is not None
        color_key = api.RGB(255,0,255)
        key_brush = None
        fields = {}
        showing_settings = False
        settings_error = ''
        scroll = scroll_range = thought_scroll = thought_range = thought_top = 0
        composing = False
        suppress_enter = False
        name = 'Stellaria.BasicX.Output.'+uuid4().hex
        registered = False
        hotkey = False

        def toggle_settings():
            nonlocal showing_settings,settings_error
            showing_settings = not showing_settings
            settings_error = ''
            requested,_ = self.settings.snapshot()
            for key,field in fields.items():
                if showing_settings:
                    gui.SetWindowText(field,f'{getattr(requested,key):g}')
                gui.ShowWindow(field,con.SW_SHOW if showing_settings else con.SW_HIDE)
            gui.ShowWindow(edit,con.SW_HIDE if showing_settings else con.SW_SHOW)
            gui.SetWindowText(button,tr('应用','Apply') if showing_settings else tr('发送','Send'))
            gui.SetWindowText(preferences,tr('返回','Back') if showing_settings else tr('设置','Settings'))
            gui.SetFocus(next(iter(fields.values())) if showing_settings else edit)
            gui.InvalidateRect(window,None,False)

        def save_settings():
            nonlocal settings_error
            from .live_settings import LiveSettings

            try:
                draft = LiveSettings(**{key:float(gui.GetWindowText(field)) for key,field in fields.items()})
            except ValueError as error:
                settings_error = str(error) if str(error).startswith('温度') else '请输入有效数字'
                gui.InvalidateRect(window,None,False)
                return
            self.settings.submit(draft)
            with self.lock:
                self.settings_submissions += 1
            toggle_settings()
            self.publish('正在应用参数')
            try:
                gui.SetForegroundWindow(self.target)
            except gui.error:
                pass

        def layout(width,height):
            if self.transcript is not None:
                gui.MoveWindow(edit,25,height-32,width-176,20,True)
                gui.MoveWindow(button,width-136,height-40,57,32,True)
                if preferences:
                    gui.MoveWindow(preferences,width-73,height-40,57,32,True)
                return
            edit_width = width-(172 if preferences else 94)
            gui.MoveWindow(edit,18,height-39,edit_width-16,23,True)
            gui.MoveWindow(button,edit_width+18,height-44,66,32,True)
            if preferences:
                gui.MoveWindow(preferences,width-78,height-44,66,32,True)
                for index,field in enumerate(fields.values()):
                    cell=(width-32)//2
                    gui.MoveWindow(field,16+(index%2)*cell,58+(index//2)*54,cell-10,24,True)
        instance = api.GetModuleHandle(None)

        def send_task():
            prompt = gui.GetWindowText(edit).strip()
            if not prompt:
                return
            self.on_submit(prompt)
            gui.SetWindowText(edit, '')
            if self.transcript is not None:
                self.publish(tr('正在提交 Prompt','Sending task'))
            else:
                self.publish(tr('已提交任务','Sent'),'',thinking='')
            with self.lock:
                self.submissions += 1
            try:
                gui.SetForegroundWindow(self.target)
            except gui.error:
                # The target may require an explicit click to regain focus.
                pass

        @subclass_type
        def on_edit(hwnd, message, wp, lp, *_):
            nonlocal composing,suppress_enter,scroll,thought_scroll
            if message == 0x010D:  # WM_IME_STARTCOMPOSITION
                composing = True
            elif message == 0x010E:  # WM_IME_ENDCOMPOSITION
                composing = False
            elif message == con.WM_KEYDOWN and wp == con.VK_RETURN:
                if not composing:
                    if not lp & (1<<30) and not suppress_enter:
                        save_settings() if showing_settings else send_task()
                    suppress_enter = True
                    return 0
                suppress_enter = True
            elif message == con.WM_CHAR and wp == con.VK_RETURN and suppress_enter:
                return 0
            elif message == con.WM_KEYUP and wp == con.VK_RETURN:
                suppress_enter = False
                return 0
            elif message == con.WM_KILLFOCUS:
                suppress_enter = False
            elif self.transcript is not None and message==con.WM_KEYDOWN and wp in (con.VK_PRIOR,con.VK_NEXT):
                delta = 92 if wp==con.VK_PRIOR else -92
                if api.GetKeyState(con.VK_CONTROL)<0:
                    thought_scroll = max(0,min(thought_range,thought_scroll+delta))
                else:
                    scroll = max(0,min(scroll_range,scroll+delta))
                gui.InvalidateRect(window,None,False)
                return 0
            return comctl.DefSubclassProc(hwnd,message,wp,lp)

        def draw_card(dc, box, label, value, color, reveal):
            x,y,right,bottom = box
            gui.SelectObject(dc,card)
            gui.SelectObject(dc,line)
            gui.RoundRect(dc,x,y,right,bottom,13,13)
            gui.SetTextColor(dc,color)
            gui.SelectObject(dc,heading_font)
            gui.DrawText(dc,label,-1,(x+10,y+5,right-10,y+24),con.DT_SINGLELINE | con.DT_NOPREFIX)
            gui.SetTextColor(dc,api.RGB(*(round(base+(end-base)*reveal)
                                         for base,end in zip((136,158,187),(237,241,248),strict=True))))
            gui.SelectObject(dc,body_font)
            gui.DrawText(dc,value,-1,(x+10,y+24,right-10,bottom-5),
                         con.DT_WORDBREAK | con.DT_NOPREFIX | con.DT_END_ELLIPSIS | con.DT_EDITCONTROL)

        def draw_log(dc, width, region, events, offset, title, color):
            text = api.RGB(231,234,240)
            gui.SelectObject(dc,card)
            gui.SelectObject(dc,line)
            gui.RoundRect(dc,12,region[0],width-12,region[1],16,16)
            gui.SetTextColor(dc,api.RGB(*color))
            gui.DrawText(dc,title,-1,(23,region[0]+4,width-23,region[0]+23),con.DT_SINGLELINE|con.DT_NOPREFIX)
            flags = con.DT_WORDBREAK|con.DT_NOPREFIX|con.DT_EDITCONTROL
            rows = []
            for kind,value in events:
                left = 23 if kind=='thinking' else 68
                measure = W.RECT(0,0,width-left-24,0)
                user32.DrawTextW(dc,value,-1,C.byref(measure),flags|con.DT_CALCRECT)
                rows.append((kind,value,max(17,measure.bottom)+6,left))
            top = region[0]+24
            span = region[1]-top-6
            total = sum(row[2] for row in rows)
            limit = max(0,total-span)
            offset = min(offset,limit)
            y = top-limit+offset
            labels = {'prompt':(tr('你','You'),(179,207,255)),'action':(tr('动作','Action'),(166,235,216)), 'status':(tr('状态','Status'),(247,195,147))}
            clipped = gui.SaveDC(dc)
            try:
                gdi32.IntersectClipRect(dc,17,top,width-20,region[1]-6)
                for kind,value,row_height,left in rows:
                    if y+row_height>top and y<region[1]:
                        if kind in labels:
                            label,tint = labels[kind]
                            gui.SetTextColor(dc,api.RGB(*tint))
                            gui.DrawText(dc,label,-1,(23,y,65,y+17),con.DT_SINGLELINE|con.DT_NOPREFIX)
                        gui.SetTextColor(dc,text)
                        user32.DrawTextW(dc,value,-1,C.byref(W.RECT(left,y,width-24,y+row_height-4)),flags)
                    y += row_height
            finally:
                gui.RestoreDC(dc,clipped)
            if limit:
                marker = top+round(max(0,span-13)*(1-offset/limit))
                gui.FillRect(dc,(width-19,marker,width-16,marker+13),send_pressed)
            return offset,limit

        def draw_transcript(dc, width, height, status, events, metrics, preview):
            nonlocal scroll,scroll_range,thought_scroll,thought_range,thought_top
            gui.SelectObject(dc,heading_font)
            gui.SetTextColor(dc,api.RGB(231,234,240))
            gui.DrawText(dc,'Lumine 2 SPX Edition',-1,(16,8,width-16,26),con.DT_SINGLELINE|con.DT_NOPREFIX)
            gui.SelectObject(dc,body_font)
            gui.SetTextColor(dc,api.RGB(169,234,220))
            gui.DrawText(dc,status,-1,(16,29,width-16,48),con.DT_SINGLELINE|con.DT_END_ELLIPSIS|con.DT_NOPREFIX)
            if metrics:
                gui.SetTextColor(dc,api.RGB(153,162,178))
                gui.DrawText(dc,metrics,-1,(16,49,width-16,67),con.DT_SINGLELINE|con.DT_END_ELLIPSIS|con.DT_NOPREFIX)
            bottom = height-48
            actions = [event for event in events if event[0]!='thinking']
            thoughts = [event for event in events if event[0]=='thinking']
            title = tr('思考','Thinking')
            if preview is not None:
                value,tokens = preview
                title = tr(f'思考中 · {tokens} token',f'Thinking · {tokens} tokens') if tokens else tr('思考中','Thinking…')
                if value:
                    thoughts.append(('thinking',value))
            if thoughts or preview is not None:
                thought_top = bottom-min(100,max(56,(bottom-70)//3))
                thought_scroll,thought_range = draw_log(dc,width,(thought_top,bottom),thoughts,thought_scroll,
                                                        title,(215,194,253))
                action_bottom = thought_top-6
            else:
                action_bottom = thought_top = bottom
                thought_scroll = thought_range = 0
            scroll,scroll_range = draw_log(dc,width,(70,action_bottom),actions,scroll,tr('任务与动作','Task and actions'),(166,235,216))
            if edit and not split:
                gui.SelectObject(dc,edit_brush)
                gui.SelectObject(dc,line)
                gui.RoundRect(dc,14,height-40,width-144,height-8,16,16)

        drag = None

        def on_message(hwnd, message, wp, lp):
            nonlocal drag
            if message==con.WM_LBUTTONDOWN and split and hwnd==window and C.c_short(lp>>16).value<38:
                drag = gui.GetCursorPos(),self.offset
                gui.SetCapture(hwnd)
                return 0
            if message==con.WM_MOUSEMOVE and drag:
                (x,y),(dx,dy) = drag
                cx,cy = gui.GetCursorPos()
                self.offset = dx+cx-x,dy+cy-y
                return 0
            if message==con.WM_LBUTTONUP and drag:
                drag = None
                gui.ReleaseCapture()
                return 0
            if message==con.WM_CAPTURECHANGED:
                drag = None
            nonlocal scroll,thought_scroll
            if message==con.WM_NCHITTEST:
                return con.HTCLIENT if edit and (not split or hwnd==composer or gui.GetForegroundWindow()==composer) else con.HTTRANSPARENT
            if message == con.WM_MOUSEACTIVATE:
                x,y = gui.GetCursorPos()
                for child in (edit,button,preferences,*fields.values()):
                    if child and gui.IsWindowVisible(child):
                        left,top,right,bottom = gui.GetWindowRect(child)
                        if left<=x<right and top<=y<bottom:
                            return con.MA_ACTIVATE
                return con.MA_NOACTIVATE
            if message == con.WM_COMMAND and wp == task_button and button:
                save_settings() if showing_settings else send_task()
                return 0
            if message == con.WM_COMMAND and wp == settings_button and preferences:
                (self.on_settings or toggle_settings)()
                return 0
            if message==con.WM_MOUSEWHEEL and self.transcript is not None:
                _,y = gui.ScreenToClient(hwnd,(C.c_short(lp).value,C.c_short(lp>>16).value))
                delta = C.c_short(wp>>16).value//3
                if y>=thought_top:
                    thought_scroll = max(0,min(thought_range,thought_scroll+delta))
                else:
                    scroll = max(0,min(scroll_range,scroll+delta))
                gui.InvalidateRect(hwnd,None,False)
                return 0
            if message == con.WM_HOTKEY and wp == task_hotkey and edit:
                if gui.GetForegroundWindow() in (self.target,hwnd,composer):
                    try:
                        gui.SetForegroundWindow(composer or hwnd)
                        gui.SetFocus(next(iter(fields.values())) if showing_settings else edit)
                    except gui.error:
                        pass
                return 0
            if message == con.WM_CTLCOLOREDIT:
                gui.SetTextColor(wp,api.RGB(238,243,253))
                gui.SetBkColor(wp,api.RGB(27,30,37) if self.transcript is not None else api.RGB(37,49,67))
                return edit_brush
            if message == con.WM_DRAWITEM and wp in (task_button,settings_button):
                item = OwnerDraw.from_address(lp)
                saved = gui.SaveDC(item.dc)
                try:
                    rect = item.rect
                    primary = wp==task_button
                    gui.FillRect(item.dc,(rect.left,rect.top,rect.right,rect.bottom),background)
                    gui.SelectObject(item.dc,(send_pressed if item.state & 1 else send_brush) if primary else edit_brush)
                    gui.SelectObject(item.dc,line)
                    gui.RoundRect(item.dc,rect.left,rect.top,rect.right,rect.bottom,12,12)
                    gui.SelectObject(item.dc,heading_font)
                    gui.SetTextColor(item.dc,api.RGB(13,29,50) if primary else api.RGB(221,233,248))
                    gui.SetBkMode(item.dc,con.TRANSPARENT)
                    label = (tr('应用','Apply') if showing_settings else tr('发送','Send')) if primary else (tr('返回','Back') if showing_settings else tr('设置','Settings'))
                    gui.DrawText(item.dc,label,-1,(rect.left,rect.top,rect.right,rect.bottom),
                                 con.DT_SINGLELINE | con.DT_CENTER | con.DT_VCENTER)
                finally:
                    gui.RestoreDC(item.dc,saved)
                return 1
            if message == con.WM_ERASEBKGND:
                return 1
            if message != con.WM_PAINT:
                return gui.DefWindowProc(hwnd, message, wp, lp)
            dc, paint = gui.BeginPaint(hwnd)
            saved = gui.SaveDC(dc)
            try:
                rect = gui.GetClientRect(hwnd)
                if hwnd==composer:
                    gui.FillRect(dc,rect,key_brush)
                    gui.SelectObject(dc,edit_brush)
                    gui.SelectObject(dc,line)
                    gui.RoundRect(dc,14,8,rect[2]-144,40,16,16)
                    return 0
                gui.FillRect(dc, rect, background)
                gui.SetBkMode(dc, con.TRANSPARENT)
                with self.lock:
                    status, output, thought = self.output
                    changed = self.content_changed
                    events = tuple(self.transcript or ())
                    metrics = self.telemetry
                    preview = self.thinking_preview
                    if self.actual_rect is not None:
                        self.painted_frames += 1
                if self.folded and split:
                    gui.SetTextColor(dc,api.RGB(166,235,216))
                    gui.DrawText(dc,status,-1,(14,10,rect[2]-14,38),con.DT_SINGLELINE|con.DT_END_ELLIPSIS)
                    return 0
                if self.transcript is not None and not showing_settings:
                    draw_transcript(dc,*rect[2:],status,events,metrics,preview)
                    return 0
                gui.SetTextColor(dc, api.RGB(160, 210, 255))
                gui.SelectObject(dc, heading_font)
                gui.DrawText(dc, self.title+'  ·  '+status, -1, (14, 8, rect[2]-14, 29),
                             con.DT_SINGLELINE | con.DT_NOPREFIX | con.DT_END_ELLIPSIS)
                width,height = rect[2:]
                if showing_settings:
                    gui.SelectObject(dc,body_font)
                    gui.SetTextColor(dc,api.RGB(196,212,235))
                    cell = (width-32)//2
                    for index,(_,label) in enumerate(self.settings.snapshot()[0].fields):
                        left,top = 16+(index%2)*cell,37+(index//2)*54
                        gui.DrawText(dc,label,-1,(left,top,left+cell,top+19),con.DT_SINGLELINE | con.DT_NOPREFIX)
                    if settings_error:
                        gui.SetTextColor(dc,api.RGB(255,170,164))
                        gui.DrawText(dc,settings_error,-1,(16,height-63,width-12,height-44),
                                     con.DT_SINGLELINE | con.DT_END_ELLIPSIS)
                else:
                    lower = height-(52 if edit else 10)
                    divider = 34+(lower-34)//2
                    elapsed = min(1.,(perf_counter()-changed)/.18)
                    reveal = 1-(1-elapsed)**3
                    draw_card(dc,(12,32,width-12,divider),'Action',output or '等待动作',api.RGB(161,217,253),reveal)
                    draw_card(dc,(12,divider+6,width-12,lower),'Thinking',thought or '等待思考',api.RGB(193,182,250),reveal)
                    if edit:
                        gui.SelectObject(dc,edit_brush)
                        gui.SelectObject(dc,line)
                        gui.RoundRect(dc,12,height-44,width-(158 if preferences else 80),height-12,12,12)
            finally:
                gui.RestoreDC(dc,saved)
                gui.EndPaint(hwnd, paint)
            return 0

        try:
            if self.transcript is not None:
                colors = ((12,13,17),(19,21,27),(27,30,37),(166,226,211),(111,175,161),(47,54,66))
            else:
                colors = ((18,24,35),(25,35,50),(37,49,67),(140,193,238),(102,170,226),(84,111,148))
            background,card,edit_brush,send_brush,send_pressed = (gui.CreateSolidBrush(api.RGB(*rgb)) for rgb in colors[:5])
            line = gui.CreatePen(con.PS_SOLID,1,api.RGB(*colors[5]))
            font = gui.LOGFONT()
            font.lfFaceName, font.lfHeight, font.lfWeight = 'Microsoft YaHei UI', -15, 600
            heading_font = gui.CreateFontIndirect(font)
            font.lfWeight = 400
            body_font = gui.CreateFontIndirect(font)
            cls = gui.WNDCLASS()
            cls.lpszClassName, cls.hInstance, cls.lpfnWndProc = name, instance, on_message
            gui.RegisterClass(cls)
            registered = True
            style = con.WS_EX_TOOLWINDOW | con.WS_EX_LAYERED
            if self.on_submit is None or split:
                style |= con.WS_EX_NOACTIVATE | con.WS_EX_TRANSPARENT
            window = gui.CreateWindowEx(style,name,self.title,con.WS_POPUP,0,0,1,1,0,0,instance,None)
            opacity = self.opacity or (235 if self.transcript is not None else 221)
            gui.SetLayeredWindowAttributes(window,0,opacity,con.LWA_ALPHA)
            if self.exclude_desktop_capture:
                self.capture_excluded = bool(user32.SetWindowDisplayAffinity(window,0x11))
            if split:
                key_brush = gui.CreateSolidBrush(color_key)
                composer = gui.CreateWindowEx(con.WS_EX_TOOLWINDOW|con.WS_EX_LAYERED,name,self.title,
                    con.WS_POPUP,0,0,1,1,0,0,instance,None)
                gui.SetLayeredWindowAttributes(composer,color_key,opacity,con.LWA_ALPHA|con.LWA_COLORKEY)
                if self.exclude_desktop_capture:
                    self.capture_excluded = bool(user32.SetWindowDisplayAffinity(composer,0x11)) and self.capture_excluded
            input_window = composer or window
            if self.on_submit is not None:
                edit = gui.CreateWindowEx(0,'EDIT','',con.WS_CHILD | con.WS_VISIBLE | con.ES_AUTOHSCROLL,
                                          0,0,1,1,input_window,1002,instance,None)
                button = gui.CreateWindowEx(0,'BUTTON',tr('发送','Send'),con.WS_CHILD | con.WS_VISIBLE | con.BS_OWNERDRAW,
                                            0,0,1,1,input_window,task_button,instance,None)
                gui.SendMessage(edit,con.WM_SETFONT,body_font,True)
                gui.SendMessage(edit,0x00C5,512,0)  # EM_SETLIMITTEXT
                gui.SendMessage(edit,0x00D3,3,3 | (3<<16))  # EM_SETMARGINS
                user32.SendMessageW.argtypes = [W.HWND,W.UINT,W.WPARAM,C.c_wchar_p]
                user32.SendMessageW.restype = C.c_ssize_t
                user32.SendMessageW(edit,0x1501,1,tr('输入任务，按回车发送','Type a task and press Enter'))  # EM_SETCUEBANNER
                if not comctl.SetWindowSubclass(edit,on_edit,1,0):
                    raise C.WinError(C.get_last_error())
                if self.settings is not None or self.on_settings is not None:
                    preferences = gui.CreateWindowEx(0,'BUTTON',tr('设置','Settings'),con.WS_CHILD | con.WS_VISIBLE | con.BS_OWNERDRAW,
                                                      0,0,1,1,input_window,settings_button,instance,None)
                if self.settings is not None and self.on_settings is None:
                    for index,(key,_) in enumerate(self.settings.snapshot()[0].fields):
                        field = gui.CreateWindowEx(0,'EDIT','',con.WS_CHILD | con.ES_AUTOHSCROLL,
                                                  0,0,1,1,window,1010+index,instance,None)
                        fields[key] = field
                        gui.SendMessage(field,con.WM_SETFONT,body_font,True)
                        gui.SendMessage(field,0x00C5,16,0)
                        gui.SendMessage(field,0x00D3,3,6 | (6<<16))
                        if not comctl.SetWindowSubclass(field,on_edit,1,0):
                            raise C.WinError(C.get_last_error())
            self.ready.set()
            previous_rect = None
            foreground_before = None
            shown_at = 0.
            alpha = opacity
            log_click_through = split
            show_topmost = con.SWP_NOACTIVATE|con.SWP_NOOWNERZORDER|con.SWP_SHOWWINDOW
            while not self.stop.is_set():
                gui.PumpWaitingMessages()
                if not gui.IsWindow(self.target):
                    break
                foreground = gui.GetForegroundWindow()
                game_owns_focus = (foreground==self.target or
                    bool(foreground and gui.GetAncestor(foreground,con.GA_ROOTOWNER)==self.target))
                visible = not self.hidden and (game_owns_focus or foreground==window or composer is not None and foreground==composer) and not gui.IsIconic(self.target)
                if split and log_click_through!=(foreground!=composer):
                    log_click_through = foreground!=composer
                    gui.SetWindowLong(window,con.GWL_EXSTYLE,style if log_click_through else style&~con.WS_EX_TRANSPARENT)
                self.log_click_through = log_click_through
                if visible:
                    _, _, width, height = gui.GetClientRect(self.target)
                    visible = width > 0 and height > 0
                if visible:
                    left, top = gui.ClientToScreen(self.target, (0, 0))
                    monitor = api.MonitorFromWindow(self.target,con.MONITOR_DEFAULTTONEAREST)
                    work = api.GetMonitorInfo(monitor)['Work']
                    if self.position=='side':
                        box = side_panel_rect((left,top,left+width,top+height),work)
                    else:
                        box = bottom_left_panel_rect((left,top,left+width,top+height),
                                                     transcript=self.transcript is not None,work=work)
                    if box and split:
                        x,y,w,h = box
                        # Recompute from client and monitor coordinates on every move.
                        dpi = user32.GetDpiForWindow(self.target) or 96
                        ratio = self.scale*dpi/9600
                        w = min(max(300,round(w*ratio)),work[2]-work[0])
                        h = min(90 if self.folded else max(260,round(h*ratio)),work[3]-work[1])
                        x = min(max(work[0],x+self.offset[0]),work[2]-w)
                        y = min(max(work[1],y+box[3]-h+self.offset[1]),work[3]-h)
                        box = x,y,w,h
                    visible = box is not None
                    if visible and box != previous_rect:
                        width,height = box[2:]
                        radius = 26 if self.transcript is not None else 22
                        gui.SetWindowRgn(window,gui.CreateRoundRectRgn(0,0,width+1,height+1,radius,radius),True)
                        if edit:
                            layout(width,48 if split else height)
                        if previous_rect is None:
                            shown_at = perf_counter()
                        gui.SetWindowPos(window,con.HWND_TOPMOST,*box,show_topmost)
                        if composer:
                            gui.SetWindowPos(composer,con.HWND_TOPMOST,box[0],box[1]+height-48,width,48,show_topmost)
                        with self.lock:
                            self.actual_rect = box
                            self.input_rect = gui.GetWindowRect(edit) if edit else None
                        previous_rect = box
                    elif visible and game_owns_focus:
                        # Some games restore their own topmost band as focus or
                        # display modes change, even when their client rect is stable.
                        above = user32.GetWindow(window,con.GW_HWNDPREV)
                        visited = set()
                        while above and above not in (self.target,foreground) and above not in visited:
                            visited.add(above)
                            above = user32.GetWindow(above,con.GW_HWNDPREV)
                        if above or foreground!=foreground_before:
                            retain_rect = show_topmost|con.SWP_NOMOVE|con.SWP_NOSIZE
                            gui.SetWindowPos(window,con.HWND_TOPMOST,0,0,0,0,retain_rect)
                            if composer:
                                gui.SetWindowPos(composer,con.HWND_TOPMOST,0,0,0,0,retain_rect)
                if not visible and previous_rect is not None:
                    gui.ShowWindow(window, con.SW_HIDE)
                    if composer:
                        gui.ShowWindow(composer,con.SW_HIDE)
                    previous_rect = None
                    with self.lock:
                        self.input_rect = None
                foreground_before = foreground
                if edit and visible and not hotkey and previous_rect is not None:
                    hotkey = bool(user32.RegisterHotKey(input_window,task_hotkey,0x4006,con.VK_RETURN))
                    self.task_shortcut = self.task_shortcut or hotkey
                elif hotkey and not visible:
                    user32.UnregisterHotKey(input_window,task_hotkey)
                    hotkey = False
                now = perf_counter()
                animating = visible and now-self.content_changed<.20
                if visible:
                    fade = min(1.,(now-shown_at)/.16)
                    target_alpha = round(opacity*(1-(1-fade)**3))
                    if target_alpha!=alpha:
                        gui.SetLayeredWindowAttributes(window,0,target_alpha,con.LWA_ALPHA)
                        if composer:
                            gui.SetLayeredWindowAttributes(composer,color_key,target_alpha,con.LWA_ALPHA|con.LWA_COLORKEY)
                        alpha = target_alpha
                    animating = animating or fade<1.
                if self.changed.is_set() or animating:
                    self.changed.clear()
                    gui.InvalidateRect(window, None, False)
                    if composer:
                        gui.InvalidateRect(composer,None,False)
                self.changed.wait(.016 if animating else .05)
        except BaseException as exc:
            self.failure = exc
        finally:
            self.ready.set()
            if window:
                if hotkey:
                    user32.UnregisterHotKey(input_window,task_hotkey)
                if composer:
                    gui.DestroyWindow(composer)
                gui.DestroyWindow(window)
            if registered:
                gui.UnregisterClass(name, instance)
            for item in (background,card,edit_brush,send_brush,send_pressed,line,heading_font,body_font,key_brush):
                if item:
                    gui.DeleteObject(item)
            if previous:
                user32.SetThreadDpiAwarenessContext(previous)
