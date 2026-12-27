"""Launcher: memasang Python, PyTorch (sesuai GPU), dan Ultralytics lewat uv, lalu menjalankan yolo.py."""
import os, sys, json, shutil, shlex, subprocess, threading, queue
import tkinter as tk
from tkinter import ttk, messagebox
import stat

WIN = os.name == "nt"
RES = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(os.environ.get("LOCALAPPDATA") if WIN else os.path.expanduser("~/.local/share"), "YoloLabeler")
VENV = os.path.join(BASE, "venv")
PY = os.path.join(VENV, "Scripts", "python.exe") if WIN else os.path.join(VENV, "bin", "python")
NOWIN = {"creationflags": 0x08000000} if WIN else {}


def clean_env():
    """Buang variabel milik PyInstaller agar tidak merusak Python di venv."""
    env = dict(os.environ)
    for k in ("TCL_LIBRARY", "TK_LIBRARY", "PYTHONHOME", "PYTHONPATH", "LD_LIBRARY_PATH"):
        env.pop(k, None)
    if env.get("LD_LIBRARY_PATH_ORIG"):
        env["LD_LIBRARY_PATH"] = env["LD_LIBRARY_PATH_ORIG"]
    return env


def uv_bin():
    p = os.path.join(RES, "uv.exe" if WIN else "uv")
    return p if os.path.exists(p) else shutil.which("uv")


# nama paket pip -> nama modul
NEED = {"torch": "torch", "torchvision": "torchvision", "ultralytics": "ultralytics", "pillow": "PIL",
        "opencv-python": "cv2", "psutil": "psutil", "pyyaml": "yaml", "pip": "pip",
        # dibutuhkan untuk memuat model YOLOv5 asli
        "setuptools<81": "pkg_resources", "pandas": "pandas", "requests": "requests",
        "tqdm": "tqdm", "seaborn": "seaborn", "ipython": "IPython",
        "matplotlib": "matplotlib", "scipy": "scipy", "tensorboard": "tensorboard"}
CHECK = """
import json
missing = []
for pkg, mod in %r.items():
    try:
        __import__(mod)
    except Exception:
        missing.append(pkg)
try:
    import torch
    cuda = torch.cuda.is_available()
except Exception:
    cuda = False
try:
    import tkinter
except Exception:
    missing.append("tkinter")
print("CHECK=" + json.dumps([missing, cuda]))
""" % NEED


def check(python):
    """-> (paket yang belum ada, GPU terpakai) atau None bila Python tidak bisa dijalankan."""
    try:
        out = subprocess.run([python, "-c", CHECK], capture_output=True, text=True, timeout=180,
                             env=clean_env(), **NOWIN).stdout
        return json.loads(out.split("CHECK=")[1])
    except Exception:
        return None


def has_nvidia():
    exe = shutil.which("nvidia-smi")
    try:
        return bool(exe) and subprocess.run([exe, "-L"], capture_output=True, env=clean_env(), **NOWIN).returncode == 0
    except OSError:
        return False


def system_python(gpu):
    """Python di komputer yang dependensinya sudah lengkap (tidak diubah sama sekali)."""
    for name in ("python", "python3"):
        p = shutil.which(name, path=clean_env().get("PATH"))
        if p:
            r = check(p)
            if r and not r[0] and (r[1] or not gpu):
                return p
    return None


# pilihan PyTorch: label -> (nilai --torch-backend, perkiraan unduhan)
BACKENDS = {
    "Otomatis sesuai GPU (disarankan)": ("auto", "sekitar 3 GB (Windows) / 5 GB (Linux) bila ada GPU NVIDIA"),
    "GPU NVIDIA, CUDA 12.6 (driver agak lama)": ("cu126", "sekitar 3 GB (Windows) / 5 GB (Linux)"),
    "CPU saja (tanpa GPU)": ("cpu", "sekitar 0,5 sampai 1 GB"),
}
CORE = ["torch", "torchvision", "ultralytics", "pillow", "opencv-python", "psutil", "pyyaml", "pip"]
V5_EXTRA = [p for p in NEED if p not in CORE]
FLAG = os.path.join(BASE, "install.ok")
OPTIONS = os.path.join(BASE, "options.json")


def load_options():
    """Pilihan pemasangan terakhir, dipakai saat memeriksa dependensi."""
    try:
        with open(OPTIONS, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"backend": "auto", "v5": True}


def terminal_command(script):
    """Perintah untuk membuka terminal bawaan yang menjalankan script."""
    if WIN:
        return ["cmd", "/c", script]
    for term, args in (("x-terminal-emulator", ["-e"]), ("gnome-terminal", ["--"]),
                       ("konsole", ["-e"]), ("xfce4-terminal", ["-x"]), ("xterm", ["-e"])):
        if shutil.which(term):
            return [term, *args, "bash", script]
    return None


def write_script(commands):
    """Tulis script pemasangan; FLAG hanya dibuat bila semua perintah berhasil."""
    if WIN:
        path = os.path.join(BASE, "install.bat")
        lines = ["@echo off", "chcp 65001 >nul", "set UV_HTTP_TIMEOUT=300"]
        for c in commands:
            lines.append(" ".join('"%s"' % x.replace("%", "%%") for x in c) + " || goto :err")
        lines += ['echo ok> "%s"' % FLAG.replace("%", "%%"), "echo.", "echo SELESAI. Tutup jendela ini.",
                  "pause", "exit /b 0", ":err", "echo.",
                  "echo GAGAL. Baca pesan di atas, lalu jalankan lagi dari launcher.", "pause", "exit /b 1"]
    else:
        path = os.path.join(BASE, "install.sh")
        run = " && \\\n".join(" ".join(shlex.quote(x) for x in c) for c in commands)
        lines = ["export UV_HTTP_TIMEOUT=300",
                 "if %s && touch %s; then echo; echo SELESAI.; else echo; echo GAGAL, baca pesan di atas.; fi"
                 % (run, shlex.quote(FLAG)), 'read -p "Tekan Enter untuk menutup..."']
    with open(path, "w", encoding="utf-8", newline="\r\n" if WIN else "\n") as f:
        f.write("\n".join(lines) + "\n")
    return path

def find_base_python():
    """Cari Python 3.12 dari instalasi lokal Windows."""
    try:
        result = subprocess.run(
            ["py", "-3.12", "-c", "import sys; print(sys.executable)"],
            capture_output=True,
            text=True,
            timeout=15,
            env=clean_env()
        )

        python = result.stdout.strip()

        if result.returncode == 0 and os.path.isfile(python):
            return python

    except (OSError, subprocess.SubprocessError):
        pass

    raise RuntimeError(
        "Python 3.12 tidak ditemukan. "
        "Silakan instal Python 3.12 x64 terlebih dahulu."
    )

def reset_venv():
    """Hapus virtual environment lama secara aman di Windows."""
    if not os.path.exists(VENV):
        return

    def handle_error(func, path, exc_info):
        try:
            os.chmod(path, stat.S_IWRITE)
            func(path)
        except OSError:
            raise

    try:
        shutil.rmtree(VENV, onerror=handle_error)
    except OSError as e:
        raise RuntimeError(
            f"Gagal menghapus virtual environment lama:\n"
            f"{VENV}\n\n"
            f"Pastikan tidak ada proses Python yang sedang menggunakannya.\n"
            f"Detail: {e}"
        )

    if os.path.exists(VENV):
        raise RuntimeError("Folder venv lama masih tersisa.")
class Launcher:
    def __init__(self, root):
        self.root, self.q = root, queue.Queue()
        root.title("YOLO Auto-Labeler - Launcher")
        self.splash = ttk.Frame(root, padding=24)
        ttk.Label(self.splash, text="Memeriksa dependensi, mohon tunggu...").pack()
        self.bar = ttk.Progressbar(self.splash, mode="indeterminate", length=320)
        self.bar.pack(pady=8)
        f = self.form = ttk.Frame(root, padding=12)
        ttk.Label(f, text="PyTorch:").pack(anchor="w")
        self.backend = tk.StringVar(value=next(iter(BACKENDS)))
        cb = ttk.Combobox(f, textvariable=self.backend, values=list(BACKENDS), state="readonly", width=60)
        cb.pack(fill="x", pady=2)
        cb.bind("<<ComboboxSelected>>", lambda e: self.show_estimate())
        self.v5 = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Dukungan model YOLOv5 asli (best.pt dari repo yolov5)",
                        variable=self.v5).pack(anchor="w", pady=4)
        self.estimate = tk.StringVar()
        ttk.Label(f, textvariable=self.estimate).pack(anchor="w")
        row = ttk.Frame(f)
        row.pack(pady=8)
        self.buttons = [ttk.Button(row, text="Unduh / pasang library", command=self.install)]
        self.buttons[0].pack(side="left", padx=4)
        self.status = tk.StringVar(value="Library belum lengkap. Pilih opsi lalu unduh; aplikasi terbuka otomatis setelahnya.")
        ttk.Label(f, textvariable=self.status, wraplength=420).pack(anchor="w")
        self.show_estimate()
        self.poll()
        if "--setup" in sys.argv:
            self.show_options()
        else:
            self.auto_start()

    def auto_start(self):
        self.form.pack_forget()
        self.splash.pack(fill="both", expand=True)
        self.bar.start(15)
        opt = load_options()
        self.background(self.find_python, opt["backend"] != "cpu", opt["v5"])

    def show_options(self, message=None):
        self.bar.stop()
        self.splash.pack_forget()
        self.form.pack(fill="both", expand=True)
        self.root.deiconify()
        if message:
            self.status.set(message)

    def show_estimate(self):
        self.estimate.set("Perkiraan unduhan: " + BACKENDS[self.backend.get()][1])

    def busy(self, on, text):
        self.status.set(text)
        for b in self.buttons:
            b.config(state="disabled" if on else "normal")

    def background(self, fn, *args):
        def run():
            try:
                self.q.put(fn(*args))
            except Exception as ex:
                self.q.put(("fail", str(ex)))
        threading.Thread(target=run, daemon=True).start()

    # ---- pasang lewat terminal
    def install(self):
        self.busy(True, "Memeriksa yang sudah terpasang...")
        os.makedirs(BASE, exist_ok=True)
        with open(OPTIONS, "w", encoding="utf-8") as f:
            json.dump({"backend": BACKENDS[self.backend.get()][0], "v5": self.v5.get()}, f)
        self.background(self.prepare, BACKENDS[self.backend.get()][0], self.v5.get())

    def prepare(self, backend, v5):
        os.makedirs(BASE, exist_ok=True)
        source = uv_bin()
        if not source:
            raise RuntimeError("uv tidak ditemukan (pip install uv)")
        # disalin keluar dari folder sementara PyInstaller agar terminal tetap bisa memakainya
        uv = os.path.join(BASE, os.path.basename(source))
        if os.path.abspath(source) != os.path.abspath(uv):
            shutil.copy2(source, uv)
        found = check(PY) if os.path.exists(PY) else None
        commands = []
        if not found or "tkinter" in found[0]:
            reset_venv()
            base_python = find_base_python()
            commands.append([
                uv,
                "venv",
                "--python", base_python,
                 VENV
             ])
        packages = CORE + (V5_EXTRA if v5 else [])
        cmd = [uv, "pip", "install", "--python", PY, *packages, "--torch-backend=" + backend]
        if found:
            wrong = found[1] if backend == "cpu" else (not found[1] and has_nvidia())
            if wrong:
                cmd += ["--reinstall-package", "torch", "--reinstall-package", "torchvision"]
        commands.append(cmd)
        return ("script", write_script(commands))

    def open_terminal(self, script):
        if os.path.exists(FLAG):
            os.remove(FLAG)
        command = terminal_command(script)
        if not command:
            self.busy(False, "Terminal tidak ditemukan. Jalankan manual: bash " + script)
            return
        flags = {"creationflags": subprocess.CREATE_NEW_CONSOLE} if WIN else {}
        subprocess.Popen(command, env=clean_env(), **flags)
        self.busy(False, "Pemasangan berjalan di terminal. Aplikasi terbuka otomatis setelah selesai. "
                         "Jangan jalankan pemasangan dua kali bersamaan.")
        self.buttons[0].config(state="disabled")
        self.wait_flag()

    def wait_flag(self):
        if os.path.exists(FLAG):
            self.auto_start()
        else:
            self.root.after(2000, self.wait_flag)

    # ---- jalankan aplikasi
    def find_python(self, want_gpu, v5):
        need = set(NEED) if v5 else set(CORE)
        found = check(PY) if os.path.exists(PY) else None
        if found and not need.intersection(found[0]) and "tkinter" not in found[0]:
            return ("launch", PY)
        python = system_python(want_gpu and has_nvidia())
        if python:
            return ("launch", python)
        return ("missing", None)

    def launch(self, python):
        os.makedirs(BASE, exist_ok=True)
        app = os.path.join(BASE, "yolo.py")
        shutil.copy2(os.path.join(RES, "yolo.py"), app)
        exe = python
        if WIN:
            w = os.path.join(os.path.dirname(python), "pythonw.exe")
            exe = w if os.path.exists(w) else python
        with open(os.path.join(BASE, "app.log"), "w") as lf:
            env = clean_env()
            if getattr(sys, "frozen", False):
                env["YOLO_LAUNCHER"] = sys.executable  # untuk menu "Pasang ulang library"
            proc = subprocess.Popen([exe, app], cwd=BASE, env=env, stdout=lf, stderr=lf, **NOWIN)
        self.root.withdraw()
        self.root.after(6000, self.verify, proc)

    def verify(self, proc):
        """Bila aplikasi langsung gagal, tampilkan lagi opsi pemasangan."""
        if proc.poll() not in (None, 0):
            self.show_options("Aplikasi gagal dibuka. Lihat " + os.path.join(BASE, "app.log") +
                              ", atau pasang ulang library.")
        else:
            self.root.destroy()

    def poll(self):
        while not self.q.empty():
            kind, value = self.q.get()
            if kind == "script":
                self.open_terminal(value)
            elif kind == "launch":
                self.launch(value)
            elif kind == "missing":
                self.show_options()
            else:
                self.show_options()
                self.busy(False, "Gagal.")
                messagebox.showerror("Gagal", value)
        self.root.after(100, self.poll)


if __name__ == "__main__":
    r = tk.Tk()
    Launcher(r)
    r.mainloop()
