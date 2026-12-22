"""Native Win32 panels shared by first run and the desktop menu."""
from pathlib import Path
from queue import SimpleQueue
from threading import Thread
import win32con as con
import win32gui as gui

from . import preferences, maintenance


class Panels:
    def tr(self, zh, en):
        return zh if self.prefs['language']=='zh' else en

    def panel_open(self, page):
        if self.panel:
            gui.SetForegroundWindow(self.panel)
            return
        if self.models or self.settings or self.remote_busy:
            return
        if self.session and page!='log':
            self.report(self.tr('请先结束当前捕获','Stop capture first'))
            return
        if page=='profile':
            i = gui.SendMessage(self.listbox,con.LB_GETCURSEL,0,0)
            if not 0<=i<len(self.entries):
                self.report(self.tr('请先选择窗口','Select a window first'))
                return
            self.profile_key = self.entries[i][3].casefold()
            if not self.profile_key:
                self.report(self.tr('无法识别游戏进程','Cannot identify the game process'))
                return
        self.panel = self.add_window('Lumine2SPX.Panel','Lumine 2  /  SPX Edition',
            self.panel_event,(620,510 if page=='profile' else 460),secondary=True,register=not self.panel_registered)
        self.panel_registered = True
        self.page = page
        self.panel_children = []
        self.panel_queue = SimpleQueue()
        gui.EnableWindow(self.picker,page=='log')
        self.paint_page()
        gui.ShowWindow(self.panel,con.SW_SHOWNORMAL)

    def paint_page(self):
        tr = self.tr
        for child in self.panel_children:
            gui.DestroyWindow(child)
        self.panel_children.clear()
        def add(kind,text,x,y,w,h,ident=0,style=0,font=None):
            child = self.control(self.panel,kind,text,(x,y,w,h),ident=ident,style=style,font=font)
            self.panel_children.append(child)
            return child
        def button(text,x,y,ident,width=142):
            return add('BUTTON',text,x,y,width,40,ident,con.WS_TABSTOP)
        def text(value,y,h=35):
            return add('STATIC',value,30,y,538,h)
        def edit(value,y,h,extra=0):
            return add('EDIT',value,30,y,538,h,0,con.ES_MULTILINE|con.ES_AUTOVSCROLL|
                       con.WS_VSCROLL|con.WS_TABSTOP|extra)
        p = self.page
        titles = dict(welcome='Lumine 2  /  SPX Edition',device=tr('检测设备','Device check'),
            mode=tr('选择推理方式','Where to run'),profile=tr('游戏配置','Game profile'),
            log=tr('性能与会话日志','Performance and log'),options=tr('显示与快捷键','Display and shortcuts'),
            dev=tr('开发者后端','Developer backend'))
        add('STATIC',titles[p],30,24,540,45,font=self.heading)
        if p in ('welcome','device','mode'):
            stage = ('welcome','device','mode').index(p)
            add('STATIC',f'{stage+1}   /   3',474,27,90,24,style=con.SS_RIGHT,font=self.caption)
        if p=='welcome':
            text('欢迎使用   /   Welcome',100)
            text(tr('选择界面语言，然后检查本机的推理能力。','Choose a language to start your device check.'),143)
            button('简体中文',30,218,101,255)
            button('English',305,218,102,255)
        elif p=='device':
            self.info = text(tr('正在检测…','Checking…'),100,145)
            text(tr('设备信息只在本机读取。','Device details stay on this PC.'),268)
            self.advance = button(tr('下一步','Next'),426,350,103)
            gui.EnableWindow(self.advance,False)
        elif p=='mode':
            text(tr('本机可下载或导入 .spx 文件。局域网连接需要配对文件。',
                    'Download or import an .spx file locally, or pair with a LAN server.'),83,54)
            for i,label in enumerate((tr('本机  ·  选择模型','Local  ·  Choose a model'),
                                      tr('局域网  ·  导入配对文件','LAN  ·  Import pairing file'),
                                      tr('开发者  ·  单帧测试','Developer  ·  Single-frame test'))):
                button(label,30,152+60*i,104+i,538)
            text(tr('开始任务前不会向游戏发送输入。','No game input is sent during setup.'),350)
        elif p=='dev':
            text(tr('输入已审核的 SDK 测试参数。只运行预览。','Enter reviewed SDK arguments for preview only.'),80)
            self.dev_args = edit('--sdk "" --model "" --backend "" --device "" --budget-mib 0 --trust-sha256 ""',130,166)
            button(tr('启动预览','Open preview'),426,350,110)
        elif p=='profile':
            saved = self.prefs['profiles'].get(self.profile_key,{})
            text(self.profile_key+'    /    '+tr('系统提示词','System prompt'),68)
            self.prompt_field = edit(saved.get('system',''),96,86)
            text(tr('游戏机制与操作规范','Mechanics and rules'),192)
            self.mechanics_field = edit(saved.get('mechanics',''),219,54)
            text(tr('按键说明   例如 W 前进，E 互动','Controls   e.g. W to move, E to interact'),281)
            self.keys_field = edit(saved.get('keys',''),309,53)
            add('STATIC',tr('留空使用内置提示词。TXT 仅包含自定义系统提示词。',
                'Empty fields use built-in defaults. TXT contains the custom prompt only.'),30,371,540,25,font=self.caption)
            for i,(label,cmd) in enumerate(((tr('导入 TXT','Import TXT'),107),(tr('导出 TXT','Export TXT'),113),
                    (tr('恢复默认','Reset'),114),(tr('保存','Save'),108))):
                button(label,30+137*i,404,cmd,126)
        elif p=='options':
            self.option_fields = []
            for y,key,label,values in (
                    (89,'pause',tr('暂停键 F','Pause key F'),list(range(1,13))),
                    (150,'opacity',tr('不透明度','Opacity'),[96,128,160,192,220,235,255]),
                    (211,'scale',tr('面板大小 %','Panel size %'),[75,90,100,110,125,150,175]),
                    (272,'language','语言  /  Language',['zh','en'])):
                text(label,y)
                combo = add('COMBOBOX','',322,y,220,190,0,con.CBS_DROPDOWNLIST|con.WS_TABSTOP)
                if self.prefs[key] not in values:
                    values.append(self.prefs[key])
                for v in values:
                    gui.SendMessage(combo,con.CB_ADDSTRING,0,str(v))
                gui.SendMessage(combo,con.CB_SETCURSEL,values.index(self.prefs[key]),0)
                self.option_fields.append((key,combo,values))
            button(tr('保存','Save'),426,350,108)
        else:
            self.info = text('',72,64)
            self.log_box = edit('',146,182,con.ES_READONLY)
            self.log_stamp = None
            button(tr('导出日志','Export log'),30,350,109)
            button(tr('显示 / 隐藏','Show / hide'),196,350,111)
            button(tr('展开 / 折叠','Expand / fold'),361,350,112)
        if p in ('device','log'):
            q = self.panel_queue
            def probe():
                try:
                    q.put(preferences.probe_details())
                except Exception as error:
                    q.put(str(error))
            Thread(target=probe,daemon=True).start()

    def panel_poll(self):
        if not self.panel:
            return
        if self.page in ('device','log') and not self.panel_queue.empty():
            self.device_info = self.panel_queue.get()
            if self.page=='device':
                gui.SetWindowText(self.info,self.device_info)
                gui.EnableWindow(self.advance,True)
        if self.page=='log' and self.log_stamp!=(self.device_info,self.log_counter,self.metrics):
            self.log_stamp = self.device_info,self.log_counter,self.metrics
            gui.SetWindowText(self.info,self.device_info.replace('\r\n','  ·  ')+'\r\n'+self.metrics)
            gui.SetWindowText(self.log_box,'\r\n'.join(self.events))
            gui.SendMessage(self.log_box,con.EM_LINESCROLL,0,len(self.events))

    def panel_command(self,ident):
        if ident in (101,102):
            self.prefs['language'] = 'zh' if ident==101 else 'en'
            preferences.save(self.prefs)
            self.relabel()
            self.page = 'device'
        elif ident==103:
            self.page = 'mode'
        elif ident in (104,105):
            gui.DestroyWindow(self.panel)
            gui.PostMessage(self.picker,con.WM_COMMAND,20 if ident==104 else 21,0)
            if ident==104 and self.model_ready:
                self.open_models()
            return
        elif ident==106:
            self.page = 'dev'
        elif ident==107:
            try:
                path = gui.GetOpenFileNameW(hwndOwner=self.panel,Filter='TXT\0*.txt\0\0',
                    Flags=con.OFN_FILEMUSTEXIST|con.OFN_NOCHANGEDIR)[0]
            except gui.error:
                return
            gui.SetWindowText(self.prompt_field,preferences.read_txt(path))
            return
        elif ident==113:
            try:
                path = gui.GetSaveFileNameW(hwndOwner=self.panel,Filter='TXT\0*.txt\0\0',DefExt='txt',
                    Flags=con.OFN_OVERWRITEPROMPT|con.OFN_NOCHANGEDIR)[0]
            except gui.error:
                return
            preferences.save_txt(path,gui.GetWindowText(self.prompt_field))
            return
        elif ident==114:
            for field in (self.prompt_field,self.mechanics_field,self.keys_field):
                gui.SetWindowText(field,'')
            return
        elif ident==108:
            new = {**self.prefs,'profiles':self.prefs['profiles'].copy()}
            if self.page=='profile':
                new['profiles'][self.profile_key] = dict(
                    system=preferences.profile_text(gui.GetWindowText(self.prompt_field)),
                    mechanics=preferences.profile_text(gui.GetWindowText(self.mechanics_field)),
                    keys=preferences.profile_text(gui.GetWindowText(self.keys_field)))
                if not any(new['profiles'][self.profile_key].values()):
                    del new['profiles'][self.profile_key]
            else:
                for key,combo,values in self.option_fields:
                    new[key] = values[gui.SendMessage(combo,con.CB_GETCURSEL,0,0)]
            preferences.save(new)
            self.prefs = new
            self.relabel()
            gui.DestroyWindow(self.panel)
            return
        elif ident==109:
            try:
                path = gui.GetSaveFileNameW(hwndOwner=self.panel,Filter='TXT\0*.txt\0\0',DefExt='txt',
                    Flags=con.OFN_OVERWRITEPROMPT|con.OFN_NOCHANGEDIR)[0]
            except gui.error:
                return
            Path(path).write_text(maintenance.diagnostics(self.events,self.device_info,self.metrics),encoding='utf-8')
            return
        elif ident==110:
            import shlex
            import subprocess
            import sys
            args = [v.strip('"') for v in shlex.split(gui.GetWindowText(self.dev_args),posix=False)]
            from .backend_test import BackendTest
            try:
                BackendTest.parse([sys.executable,*args])
            except SystemExit as problem:
                raise ValueError('Check SDK parameters') from problem
            subprocess.Popen([sys.executable,'-I','-B','-c',
                'from lumine2_product.app import backend_entry;backend_entry()',sys.executable,*args])
            gui.DestroyWindow(self.panel)
            return
        elif ident in (111,112):
            if self.overlay:
                self.overlay.toggle_panel(fold=ident==112)
            return
        else:
            return
        self.paint_page()

    def panel_event(self, hwnd, message, wp, lp):
        if message==con.WM_DRAWITEM:
            return self.draw_control(wp,lp)
        if message in (con.WM_CTLCOLORSTATIC,con.WM_CTLCOLORLISTBOX):
            return self.control_color(message,wp)
        if message==con.WM_CLOSE or (message==con.WM_COMMAND and wp&65535==con.IDCANCEL):
            gui.DestroyWindow(hwnd)
        elif message==con.WM_DESTROY:
            self.panel = None
            if gui.IsWindow(self.picker):
                gui.EnableWindow(self.picker,True)
        elif message==con.WM_COMMAND and wp>>16==0:
            try:
                self.panel_command(wp&65535)
            except (ValueError,OSError,gui.error) as error:
                gui.MessageBox(hwnd,str(error),'Lumine 2',con.MB_ICONERROR)
        else:
            return gui.DefWindowProc(hwnd,message,wp,lp)
        return 0
