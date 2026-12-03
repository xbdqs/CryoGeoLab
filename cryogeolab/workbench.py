"""Optional Tk desktop editor and launcher; no extra Python dependency."""
import json, subprocess, sys
from pathlib import Path

def main(smoke=False):
    import tkinter as tk
    from tkinter import ttk,filedialog,messagebox
    from .project import prepare
    root=tk.Tk();root.title('CryoGeoLab RC3 | Research project');root.geometry('1050x720')
    bar=ttk.Frame(root,padding=8);bar.pack(fill='x');status=tk.StringVar(value='Open a JSON project, validate, then run to a new directory.')
    editor=tk.Text(root,wrap='none',font=('TkFixedFont',10),undo=True);editor.pack(fill='both',expand=True,padx=8,pady=4)
    foot=ttk.Label(root,textvariable=status,wraplength=1000);foot.pack(fill='x',padx=8,pady=8)
    path=[None];proc=[None];log=[None]
    def content():return json.loads(editor.get('1.0','end'))
    def load(p):
        path[0]=Path(p);editor.delete('1.0','end');editor.insert('1.0',path[0].read_text(encoding='utf-8'));status.set(str(path[0]))
    def open_project():
        p=filedialog.askopenfilename(filetypes=[('JSON project','*.json')]);
        if p:load(p)
    def save_as():
        p=filedialog.asksaveasfilename(defaultextension='.json',filetypes=[('JSON project','*.json')]);
        if not p:return False
        try:Path(p).write_text(json.dumps(content(),indent=2,allow_nan=False),encoding='utf-8');path[0]=Path(p);status.set(str(path[0]));return True
        except Exception as exc:messagebox.showerror('Save failed',str(exc));return False
    def validate():
        try:c=content();prepare(c);status.set('Valid project: '+c['name']);return True
        except Exception as exc:status.set('Invalid project: '+str(exc));return False
    def launch():
        if proc[0] and proc[0].poll() is None:status.set('A run is already active.');return
        if not validate() or not save_as():return
        d=filedialog.askdirectory(title='Select parent directory for a NEW result folder');
        if not d:return
        out=Path(d)/content()['name'];lp=Path(d)/(content()['name']+'_run.log')
        if out.exists() or lp.exists():messagebox.showerror('Output exists','Choose a new parent or project name; existing results are never overwritten.');return
        log[0]=lp.open('x');
        try:proc[0]=subprocess.Popen([sys.executable,'-m','cryogeolab.project','run',str(path[0].resolve()),'--out',str(out.resolve())],stdout=log[0],stderr=subprocess.STDOUT)
        except Exception as exc:log[0].close();status.set(str(exc));return
        status.set('Running locally: '+str(out));
        def poll():
            code=proc[0].poll()
            if code is None:root.after(250,poll)
            else:log[0].close();status.set(('Finished: '+str(out)) if code==0 else ('Failed; inspect '+str(lp)))
        root.after(250,poll)
    def plot():
        p=filedialog.askopenfilename(title='Open metrics.csv',filetypes=[('CSV','*.csv')]);
        if not p:return
        try:
            import pandas as pd
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            df=pd.read_csv(p);win=tk.Toplevel(root);win.title('Result metrics');cols=[c for c in df.select_dtypes('number') if c!='time_s'];
            if not cols or 'time_s' not in df:raise ValueError('No numeric metrics or time_s column')
            var=tk.StringVar(value='Tmin_C' if 'Tmin_C' in cols else cols[0]);combo=ttk.Combobox(win,textvariable=var,values=cols,state='readonly');combo.pack();fig=Figure(figsize=(7,4));ax=fig.add_subplot();canvas=FigureCanvasTkAgg(fig,master=win);canvas.get_tk_widget().pack(fill='both',expand=True)
            def redraw(*_):ax.clear();ax.plot(df.time_s/60,df[var.get()],'-o');ax.set(xlabel='Time (min)',ylabel=var.get());canvas.draw()
            combo.bind('<<ComboboxSelected>>',redraw);redraw()
        except Exception as exc:messagebox.showerror('Plot failed',str(exc))
    def show_figure(fig,title):
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        win=tk.Toplevel(root);win.title(title);canvas=FigureCanvasTkAgg(fig,master=win);canvas.draw();canvas.get_tk_widget().pack(fill='both',expand=True)
    def preview():
        try:
            from .visualize import geometry_figure
            show_figure(geometry_figure(content()),'Material geometry preview')
        except Exception as exc:messagebox.showerror('Preview failed',str(exc))
    def spatial():
        p=filedialog.askopenfilename(title='Open fields.csv',filetypes=[('CSV','*.csv')])
        if not p:return
        try:
            import pandas as pd
            from .visualize import field_figure
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            f=pd.read_csv(p);cols=[c for c in f.select_dtypes('number') if c not in ('time_s','x_m','z_m')];times=sorted(f.time_s.unique());win=tk.Toplevel(root);win.title('Spatial snapshots');q=tk.StringVar(value='T_C');t=tk.StringVar(value=str(times[-1]));bar=ttk.Frame(win);bar.pack(fill='x');holder=ttk.Frame(win);holder.pack(fill='both',expand=True);canvas=[None]
            def redraw(*_):
                if canvas[0]:canvas[0].get_tk_widget().destroy()
                canvas[0]=FigureCanvasTkAgg(field_figure(f,q.get(),float(t.get())),master=holder);canvas[0].draw();canvas[0].get_tk_widget().pack(fill='both',expand=True)
            for name,var,vals in [('Quantity',q,cols),('Time (s)',t,[str(x) for x in times])]:
                ttk.Label(bar,text=name).pack(side='left');combo=ttk.Combobox(bar,textvariable=var,values=vals,state='readonly');combo.pack(side='left');combo.bind('<<ComboboxSelected>>',redraw)
            redraw()
        except Exception as exc:messagebox.showerror('Spatial plot failed',str(exc))
    for label,action in [('Open',open_project),('Save as',save_as),('Validate',validate),('Run',launch),('Plot metrics',plot),('Geometry',preview),('Spatial fields',spatial)]:ttk.Button(bar,text=label,command=action).pack(side='left',padx=4)
    def close():
        if proc[0] and proc[0].poll() is None:messagebox.showinfo('Run active','Keep this window open until the current run finishes.');return
        root.destroy()
    root.protocol('WM_DELETE_WINDOW',close)
    example=Path(__file__).resolve().parent.parent/'examples'/'roadbed_crack_feedback.json'
    if example.exists():load(example)
    if smoke:
        assert validate();preview();root.update_idletasks();root.update();root.destroy();print('Tk GUI launch and project validation passed');return
    root.mainloop()
def cli():
    import argparse, os
    from . import __version__
    p=argparse.ArgumentParser(description='CryoGeoLab graphical workbench')
    p.add_argument('--diagnose',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--version',action='version',version=__version__);a=p.parse_args()
    print(f'CryoGeoLab {__version__} | Python {sys.executable} | module {__file__}',flush=True)
    if a.diagnose:
        try:
            import tkinter as tk
            r=tk.Tk();print(f'Tk {tk.TkVersion}; windowing={r.tk.call("tk","windowingsystem")}; display OK',flush=True);r.destroy();return 0
        except Exception as exc:
            print(f'GUI unavailable: {exc}; DISPLAY={os.environ.get("DISPLAY")!r}; WAYLAND_DISPLAY={os.environ.get("WAYLAND_DISPLAY")!r}',file=sys.stderr);return 1
    print('Opening graphical workbench. Close the window to return to the terminal.',flush=True)
    try:main(a.smoke)
    except Exception as exc:
        print(f'GUI startup failed: {exc}. Run --diagnose for display details.',file=sys.stderr);return 1
    print('Workbench closed.',flush=True);return 0
if __name__=='__main__':raise SystemExit(cli())
