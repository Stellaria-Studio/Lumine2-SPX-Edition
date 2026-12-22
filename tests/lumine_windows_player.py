"""Run with the extracted Windows interpreter -I -B. Uses a private LocalAppData and no game input."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

def main():
    with TemporaryDirectory() as work:
        os.environ['LOCALAPPDATA'] = work
        from lumine2_product import app, preferences
        from lumine2_product import paired_live, inference_server
        import win32gui as gui
        import win32con as con
        assert sys.flags.isolated
        assert not preferences.read()['setup']
        files = [v.key for v in app.download_options(app.install_root(),app.probe_device())]
        assert {'MP3.5b1','MP3.5b2','official'} <= set(files)
        print('Catalog', files)
        errors = []
        class Player(app.Desktop):
            def dispatch(self,msg,native_message):
                if not hasattr(self,'checked'):
                    self.checked = True
                    try:
                        assert self.page=='welcome'
                        self.panel_command(102)
                        assert self.page=='device'
                        self.panel_command(103)
                        assert self.page=='mode'
                        gui.DestroyWindow(self.panel)
                        self.entries=[(self.picker,os.getpid(),'Sample','Example.EXE')]
                        gui.SendMessage(self.listbox,con.LB_ADDSTRING,0,'Sample')
                        gui.SendMessage(self.listbox,con.LB_SETCURSEL,0,0)
                        gui.SetWindowText(self.task_field,'Find the door')
                        self.panel_open('profile')
                        gui.SetWindowText(self.prompt_field,'Follow signs')
                        gui.SetWindowText(self.keys_field,'E to use')
                        gui.SetWindowText(self.mechanics_field,'Avoid water')
                        self.panel_command(108)
                        result = preferences.instructions('example.exe')
                        assert all(t in result for t in ('Follow signs','Avoid water','E to use'))
                        assert not preferences.instructions('other.exe') and 'door' not in result
                        self.panel_open('profile')
                        assert gui.GetWindowText(self.prompt_field)=='Follow signs'
                        path = Path(work)/'prompt.txt'
                        preferences.save_txt(path,'检查门锁')
                        assert preferences.read_txt(path)=='检查门锁'
                        self.panel_command(114)
                        self.panel_command(108)
                        assert not preferences.instructions('Example.EXE')
                        self.panel_open('options')
                        self.panel_command(108)
                        self.panel_open('log')
                        self.panel_poll()
                        gui.DestroyWindow(self.panel)
                        self.open_models()
                        assert self.models
                        gui.SendMessage(self.models,con.WM_CLOSE,0,0)
                        assert not self.models
                        print('Setup, profile roundtrip, task isolation, reset, settings, log, model panel OK')
                    except BaseException as e:
                        errors.append(e)
                    finally:
                        gui.PostMessage(self.picker,con.WM_CLOSE,0,0)
                    return
                super().dispatch(msg,native_message)
        Player().run()
        if errors:
            raise errors[0]

if __name__=='__main__':
    main()
