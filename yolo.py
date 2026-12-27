#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLO Auto-Labeler
=================
Software labeling gambar (format YOLO) dengan bantuan model YOLOv8 Anda sendiri.

Alur kerja:
  1. (opsional) File > Ekstrak frame dari video
  2. File > Buka folder gambar
  3. Model > Auto-label semua yang BARU       (model menebak label)
  4. Review: Space = benar & lanjut ke gambar BELUM reviewed berikutnya, koreksi box bila keliru
  5. File > Ekspor dataset (YOLO/Darknet/COCO/VOC, split per video) -> Model > Training
     Model > Evaluasi (lama vs baru) dan Model > Export model (ONNX, TensorRT, ...)
  6. Pakai bobot baru untuk auto-label berikutnya, ulangi.

Dependensi:   pip install pillow ultralytics opencv-python psutil
Jalankan:     python yolo_autolabeler.py [folder_gambar]

Struktur label:
  - Folder gambar bernama ".../images[/sub]"  -> label di ".../labels[/sub]"
  - selain itu                                -> label di "<folder>/labels"
  - classes.txt (nama kelas) di folder induk, status review di labels/_labeler_state.json
"""
import os
import sys
import json
import re
import shutil
import random
import threading
import queue
import subprocess
import tempfile
import time
import textwrap
# Muat torch PERTAMA (sebelum tkinter/PIL/cv2). Di Windows, urutan impor yang salah dapat
# memicu "WinError 1114 ... c10.dll" bila torch baru dimuat belakangan di proses GUI.
TORCH_ERR = ""
try:
    import torch  # noqa: F401
except Exception as _ex:
    TORCH_ERR = "%s: %s" % (type(_ex).__name__, _ex)
from xml.sax.saxutils import escape as xml_escape
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
import tkinter.font as tkfont

try:
    from PIL import Image, ImageTk, ImageOps
except ImportError:
    print("Butuh Pillow:  pip install pillow   (Linux: sudo apt install python3-pil.imagetk)")
    sys.exit(1)

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
CFG_PATH = os.path.join(os.path.expanduser("~"), ".yolo_autolabeler.json")
PALETTE = ["#ff3b30", "#0a84ff", "#30d158", "#ffd60a", "#bf5af2",
           "#ff9f0a", "#64d2ff", "#ff375f", "#a2845e", "#00c7be"]
HANDLE = 5          # ukuran handle resize (px layar)
MIN_BOX = 4         # box lebih kecil dari ini (px layar) dibuang
UNDO_LIMIT = 100
STATUS_FG = {"none": "#777777", "auto": "#c77700", "rev": "#1a8f3a"}
STATUS_MARK = {"none": "\u25cb", "auto": "\u25d0", "rev": "\u2713"}
STATUS_NAME = {"none": "BARU", "auto": "AUTO (belum direview)", "rev": "REVIEWED"}

FILTERS = [
    ("all", "Semua"),
    ("none", "Belum dilabel"),
    ("auto", "AUTO - belum direview"),
    ("auto_low", "AUTO - conf terendah dulu"),
    ("auto_empty", "AUTO - tanpa deteksi"),
    ("rev", "Reviewed"),
    ("rev_empty", "Reviewed - background (tanpa box)"),
    ("fail", "Bermasalah (hasil evaluasi)"),
]

TRAIN_SCRIPT = r'''
import sys, json
from ultralytics import YOLO
a = json.loads(sys.argv[1])
m = YOLO(a["model"])
kw = dict(data=a["data"], epochs=a["epochs"], imgsz=a["imgsz"], batch=a["batch"],
          lr0=a["lr0"], device=(a["device"] or None), project=a["project"], name=a["name"],
          workers=a["workers"], patience=a["patience"], optimizer=a["optimizer"])
if a["freeze"] > 0:
    kw["freeze"] = a["freeze"]
m.train(**kw)
print("BEST_PT=" + str(m.trainer.best))
'''

EVAL_SCRIPT = r'''
import sys, json, os, importlib, subprocess
print("Python: " + sys.executable, flush=True)
from ultralytics import YOLO
try:
    import yaml
except ImportError:
    print("PyYAML belum ada, memasang...", flush=True)
    if subprocess.call([sys.executable, "-m", "pip", "install", "pyyaml"]) != 0:
        print("Gagal memasang PyYAML. Jalankan manual:  pip install pyyaml", flush=True)
        sys.exit(2)
    importlib.invalidate_caches()
    import yaml
a = json.loads(sys.argv[1])
dev = a["device"] or None

def iou(p, q):
    iw = max(0.0, min(p[2], q[2]) - max(p[0], q[0]))
    ih = max(0.0, min(p[3], q[3]) - max(p[1], q[1]))
    inter = iw * ih
    ua = (p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - inter
    return inter / ua if ua > 0 else 0.0

d = yaml.safe_load(open(a["data"], encoding="utf-8"))
base = d.get("path") or os.path.dirname(a["data"])
vp = d["val"] if os.path.isabs(d["val"]) else os.path.join(base, d["val"])
exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
imgs = sorted(os.path.join(vp, f) for f in os.listdir(vp) if f.lower().endswith(exts))
print("Gambar val: %d" % len(imgs), flush=True)

def lbl_of(p):
    sep = os.sep
    i = p.rfind(sep + "images" + sep)
    q = p[:i] + sep + "labels" + sep + p[i + 8:] if i >= 0 else p
    return os.path.splitext(q)[0] + ".txt"

def gt_of(p):
    out = []
    try:
        for l in open(lbl_of(p)):
            t = l.split()
            if len(t) >= 5:
                x, y, w, h = [float(v) for v in t[1:5]]
                out.append((int(float(t[0])), (x - w / 2, y - h / 2, x + w / 2, y + h / 2)))
    except OSError:
        pass
    return out

for label, path in a["models"]:
    print("=== %s: %s ===" % (label, path), flush=True)
    m = YOLO(path)
    r = m.val(data=a["data"], imgsz=a["imgsz"], split="val", plots=False, verbose=False, device=dev, workers=0)
    met = {"map50": float(r.box.map50), "map": float(r.box.map), "p": float(r.box.mp), "r": float(r.box.mr)}
    tp = fp = fn = 0
    fails = {}
    for i in range(0, len(imgs), 16):
        chunk = imgs[i:i + 16]
        res = m.predict(chunk, conf=a["conf"], imgsz=a["imgsz"], verbose=False, device=dev)
        for p, rr in zip(chunk, res):
            preds = []
            if rr.boxes is not None and len(rr.boxes):
                for bb, c, cf in zip(rr.boxes.xyxyn.cpu().numpy(), rr.boxes.cls.cpu().numpy(), rr.boxes.conf.cpu().numpy()):
                    preds.append((float(cf), int(c), [float(v) for v in bb]))
                preds.sort(reverse=True)
            gts = gt_of(p)
            used = [False] * len(gts)
            t = f_ = 0
            for cf, c, bb in preds:
                best, bi = -1, 0.5
                for gi, (gc, gb) in enumerate(gts):
                    if used[gi] or gc != c:
                        continue
                    v = iou(bb, gb)
                    if v >= bi:
                        bi, best = v, gi
                if best >= 0:
                    used[best] = True
                    t += 1
                else:
                    f_ += 1
            nf = used.count(False)
            tp += t
            fp += f_
            fn += nf
            if f_ or nf:
                fails[os.path.basename(p)] = [t, f_, nf]
    met.update({"tp": tp, "fp": fp, "fn": fn, "n_img": len(imgs)})
    print("EVAL_JSON=" + json.dumps({"label": label, "path": path, "metrics": met, "fails": fails}), flush=True)
'''

# Skrip export: memasang dependensi format (ONNX) sendiri supaya error pip terlihat di log,
# dan hanya mengirim half=True bila dicentang ('half=False' memicu peringatan deprecated).
EXPORT_SCRIPT = r'''
import sys, json, importlib, importlib.util, subprocess
a = json.loads(sys.argv[1])
print("Python " + sys.version.split()[0], flush=True)
NEED = {"onnx": [("onnx", "onnx>=1.12.0,<2.0.0"),
                 ("onnxruntime", "onnxruntime"),
                 ("onnxslim", "onnxslim>=0.1.82")]}
miss = [p for mod, p in NEED.get(a["format"], []) if importlib.util.find_spec(mod) is None]
if miss:
    print("Dependensi belum ada, memasang: " + " ".join(miss), flush=True)
    rc = subprocess.call([sys.executable, "-m", "pip", "install"] + miss)
    importlib.invalidate_caches()
    if rc != 0:
        print("PIP_FAILED: pemasangan gagal (kode %s)." % rc, flush=True)
        print("Kemungkinan belum ada wheel paket ini untuk Python " + sys.version.split()[0] + ".", flush=True)
        print("Solusi: buat venv dengan Python 3.11/3.12, lalu:", flush=True)
        print("  pip install ultralytics pillow opencv-python onnx onnxruntime onnxslim", flush=True)
        sys.exit(2)
from ultralytics import YOLO
m = YOLO(a["model"])
kw = dict(format=a["format"], imgsz=a["imgsz"])
if a["half"]:
    kw["half"] = True
if a["format"] == "onnx":
    kw.update(dynamic=a["dynamic"], simplify=a["simplify"])
if a["int8"]:
    kw.update(int8=True, data=a["data"])
if a["device"]:
    kw["device"] = a["device"]
p = m.export(**kw)
print("EXPORT_PATH=" + str(p), flush=True)
'''

MODEL_FORMATS = [
    ("onnx", "ONNX (.onnx) - universal: ONNX Runtime, OpenCV DNN, TensorRT"),
    ("engine", "TensorRT (.engine) - NVIDIA/Jetson (bangun di perangkat tujuan)"),
    ("openvino", "OpenVINO - CPU/iGPU Intel"),
    ("tflite", "TensorFlow Lite (.tflite) - Android / edge"),
    ("ncnn", "NCNN - ARM / mobile"),
    ("torchscript", "TorchScript (.torchscript)"),
    ("coreml", "CoreML - macOS / iOS"),
    ("saved_model", "TensorFlow SavedModel"),
    ("pb", "TensorFlow GraphDef (.pb)"),
    ("edgetpu", "Edge TPU (Coral)"),
    ("paddle", "PaddlePaddle"),
]

YOLO_VERSIONS = {  # versi: (pola nama bobot, huruf ukuran nano..ekstra)
    "YOLOv5 (u)": ("yolov5%su.pt", "nsmlx"),
    "YOLOv6 (dari nol)": ("yolov6%s.yaml", "nsmlx"),
    "YOLOv8": ("yolov8%s.pt", "nsmlx"),
    "YOLOv9": ("yolov9%s.pt", "tsmce"),
    "YOLOv10": ("yolov10%s.pt", "nsmlx"),
    "YOLO11": ("yolo11%s.pt", "nsmlx"),
}

# (id, label, tombol bawaan)
ACTIONS = [
    ("prev", "Gambar sebelumnya", ["a", "left", "prior"]),
    ("next", "Gambar berikutnya", ["d", "right", "next"]),
    ("review", "Reviewed & lanjut", ["space", "return", "kp_enter"]),
    ("unrev", "Ke gambar belum reviewed", ["n"]),
    ("auto", "Auto-label gambar ini", ["r"]),
    ("background", "Tandai background & lanjut", ["b"]),
    ("del_box", "Hapus box (terpilih / di bawah kursor)", ["delete", "x", "backspace"]),
    ("clear_boxes", "Hapus semua box", ["Ctrl+delete"]),
    ("box_class", "Ganti kelas box (lalu tekan index 0-9)", ["e"]),
    ("copy_prev", "Salin box gambar sebelumnya", ["c"]),
    ("fit", "Paskan gambar", ["f", "0"]),
    ("hide", "Sembunyikan box", ["h"]),
    ("cross", "Garis bantu", ["g"]),
    ("box_next", "Box berikutnya", ["tab"]),
    ("box_back", "Box sebelumnya", ["Shift+tab"]),
    ("zoom_in", "Zoom masuk", ["plus", "equal", "kp_add"]),
    ("zoom_out", "Zoom keluar", ["minus", "kp_subtract"]),
    ("del_img", "Hapus gambar terpilih", ["Shift+delete"]),
    ("restore_img", "Pulihkan gambar terhapus", ["Ctrl+Shift+z"]),
    ("select_all", "Pilih semua gambar", ["Ctrl+a"]),
    ("class_order", "Urutan kelas & preset", ["Ctrl+k"]),
    ("undo", "Undo", ["Ctrl+z"]),
    ("save", "Simpan", ["Ctrl+s"]),
]
MODIFIER_KEYS = ("shift_l", "shift_r", "control_l", "control_r", "alt_l", "alt_r", "caps_lock", "num_lock")


def key_name(e):
    k = e.keysym.lower()
    if k == "iso_left_tab":
        k = "tab"
    if k.startswith("kp_") and len(k) == 4:
        k = k[3:]
    return ("Ctrl+" if e.state & 4 else "") + ("Shift+" if e.state & 1 else "") + k

# ---------------------------------------------------- model YOLOv5 asli (repo ultralytics/yolov5)
V5_URL = "https://codeload.github.com/ultralytics/yolov5/zip/refs/tags/v7.0"


def v5_repo():
    """Unduh kode YOLOv5 v7.0 sekali saja (butuh internet saat pertama kali)."""
    base = os.path.join(os.path.expanduser("~"), ".cache", "yolo_autolabeler")
    repo = os.path.join(base, "yolov5-7.0")
    if not os.path.exists(os.path.join(repo, "hubconf.py")):
        import urllib.request
        import zipfile
        os.makedirs(base, exist_ok=True)
        z = os.path.join(base, "yolov5.zip")
        urllib.request.urlretrieve(V5_URL, z)
        with zipfile.ZipFile(z) as f:
            f.extractall(base)
        os.remove(z)
    return repo


class V5Model:
    """Membungkus model v5 asli agar predict()-nya sama seperti Ultralytics."""

    def __init__(self, path):
        import pathlib
        repo = v5_repo()
        key = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
        old, posix = os.environ.get(key), pathlib.PosixPath
        os.environ[key] = "1"  # checkpoint v5 berupa pickle penuh: muat hanya file yang Anda percaya
        os.environ["YOLOv5_AUTOINSTALL"] = "false"  # dependensi diurus launcher
        if os.name == "nt":
            pathlib.PosixPath = pathlib.WindowsPath  # best.pt hasil training di Linux
        try:
            self.m = torch.hub.load(repo, "custom", path=os.path.abspath(path), source="local", verbose=False)
        finally:
            pathlib.PosixPath = posix
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        n = self.m.names
        self.names = dict(n) if isinstance(n, dict) else dict(enumerate(n))

    def predict(self, source, conf=0.25, imgsz=640, iou=0.45, max_det=300, classes=None,
                agnostic_nms=False, device=None, **_):
        import cv2
        import numpy as np
        from ultralytics.engine.results import Results
        if device not in (None, ""):
            self.m.to("cuda:%s" % device if str(device).isdigit() else device)
        self.m.conf, self.m.iou, self.m.max_det = conf, iou, max_det
        self.m.classes, self.m.agnostic = classes, agnostic_nms
        out = []
        for src in source if isinstance(source, list) else [source]:
            p = src if isinstance(src, str) else "frame.jpg"
            im = cv2.imdecode(np.fromfile(src, np.uint8), cv2.IMREAD_COLOR) if isinstance(src, str) else src
            det = self.m(im[..., ::-1].copy(), size=imgsz).xyxy[0].cpu()
            out.append(Results(im, path=p, names=self.names, boxes=det))
        return out


def load_model(path):
    from ultralytics import YOLO
    try:
        return YOLO(path)
    except Exception as first:
        if not str(path).lower().endswith(".pt"):
            raise
        try:
            return V5Model(path)
        except Exception as second:
            raise RuntimeError("Ultralytics: %s\n\nLoader YOLOv5 asli: %s" % (first, second))

# Menjalankan train.py asli YOLOv5 v7.0 dengan penyesuaian untuk library baru.
V5_TRAIN_SCRIPT = r'''
import os, sys, glob, runpy, pathlib, types
import numpy as np


class _NoRepo(Exception):
    pass


def _repo(*a, **k):
    raise _NoRepo()


# train.py hanya memakai git untuk info commit; ganti dengan tiruan agar Git tidak wajib
sys.modules["git"] = types.SimpleNamespace(Repo=_repo, exc=types.SimpleNamespace(InvalidGitRepositoryError=_NoRepo))
repo = os.environ["V5_REPO"]
sys.path.insert(0, repo)
from PIL import ImageFont
if not hasattr(ImageFont.FreeTypeFont, "getsize"):
    ImageFont.FreeTypeFont.getsize = lambda self, text: self.getbbox(text)[2:]
if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid
if os.name == "nt":
    pathlib.PosixPath = pathlib.WindowsPath

if __name__ == "__main__":
    import json, yaml
    a = json.loads(sys.argv[1])
    argv = ["train.py", "--weights", a["model"], "--data", a["data"], "--epochs", str(a["epochs"]),
            "--imgsz", str(a["imgsz"]), "--batch-size", str(a["batch"]), "--project", a["project"],
            "--name", a["name"], "--workers", str(a["workers"]), "--patience", str(a["patience"])]
    if a["device"]:
        argv += ["--device", a["device"]]
    if a["freeze"] > 0:
        argv += ["--freeze", str(a["freeze"])]
    if a["optimizer"] != "auto":
        argv += ["--optimizer", a["optimizer"]]
        with open(os.path.join(repo, "data", "hyps", "hyp.scratch-low.yaml"), encoding="utf-8") as f:
            hyp = yaml.safe_load(f)
        hyp["lr0"] = a["lr0"]
        custom = os.path.join(repo, "hyp.custom.yaml")
        with open(custom, "w", encoding="utf-8") as f:
            yaml.safe_dump(hyp, f)
        argv += ["--hyp", custom]
    sys.argv = argv
    runpy.run_path(os.path.join(repo, "train.py"), run_name="__main__")
    runs = glob.glob(os.path.join(glob.escape(a["project"]), glob.escape(a["name"]) + "*", "weights", "best.pt"))
    if runs:
        print("BEST_PT=" + os.path.abspath(max(runs, key=os.path.getmtime)))
'''


def is_v5_legacy(path):
    """True bila checkpoint dibuat oleh repo YOLOv5 asli (dibaca tanpa menjalankan pickle)."""
    import zipfile
    try:
        with zipfile.ZipFile(path) as z:
            data = z.read(next(n for n in z.namelist() if n.endswith("data.pkl")))
    except Exception:
        return False
    return b"models.yolo" in data and b"ultralytics.nn" not in data

MANUAL = [
("Mulai cepat", """ALUR KERJA DARI NOL
1. Buka folder: tombol "Buka folder" (Ctrl+O). Bila masih berupa video, pakai "Ekstrak video" dulu.
2. Atur kelas: Edit > Edit kelas. Satu nama per baris, baris pertama = index 0.
3. Beri label: tarik mouse di gambar untuk membuat box. Atau pakai model: tombol "Auto-label".
4. Periksa: tekan Space bila sudah benar, lalu lanjut ke gambar berikutnya.
5. Ekspor: tombol "Ekspor dataset" (format YOLO).
6. Latih: tombol "Training".
7. Pakai model hasil training untuk auto-label gambar baru, lalu ulangi dari langkah 3."""),
("Labeling", """MEMBUAT DAN MENGUBAH BOX
- Tarik di area kosong: box baru dengan kelas yang sedang dipilih.
- Klik box untuk memilih; seret isinya untuk memindah, seret sudutnya untuk mengubah ukuran.
- Scroll: zoom. Seret dengan klik kanan/tengah: geser. F: paskan gambar.
- Tombol 1-9: pilih kelas index 0-8 (box terpilih ikut berubah).
- E lalu 0-9: ganti kelas box terpilih atau box di bawah kursor.
- Del / X: hapus box. Ctrl+Del: hapus semua box. Ctrl+Z: undo.
- C: salin box dari gambar sebelumnya. H: sembunyikan box. G: garis bantu.

STATUS GAMBAR
- BARU: belum punya label.
- AUTO: dilabel model, belum Anda periksa.
- REVIEWED: sudah Anda periksa (Space).
- Background (B): gambar tanpa objek, berguna mengurangi salah deteksi."""),
("Gambar & video", """EKSTRAK FRAME
File > Ekstrak frame dari video. "Setiap N frame": pada video 30 fps, N=10 berarti 3 gambar per detik.
N kecil = banyak gambar yang mirip. N 10-30 biasanya cukup.

HAPUS GAMBAR
- Shift+Del: hapus gambar aktif.
- Banyak sekaligus: Ctrl/Shift+klik di daftar, atau Ctrl+A, lalu Shift+Del.
- Ctrl+Shift+Z: pulihkan (selama aplikasi belum ditutup). File dipindah ke folder _trash."""),
("Kelas & shortcut", """URUTAN KELAS (Ctrl+K)
Posisi dalam daftar = index kelas. Pakai Naik, Turun, atau Rotate, lalu Terapkan.
ID di file label ikut disesuaikan dan label lama dicadangkan di folder _backup.
Preset: simpan urutan dengan sebuah nama untuk dipakai lagi.
Setelah urutan berubah, latih ulang model. Evaluasi dan tes video memakai urutan milik model.

SHORTCUT
Bantuan > Atur shortcut: pilih aksi, klik Ubah, tekan tombol baru.
Esc, 1-9, dan Ctrl+O tidak bisa diganti. Daftar aktif ada di Bantuan > Pintasan keyboard."""),
("Auto-label", """- Model > Pilih model (.pt): pilih bobot Anda (v5 asli, v5u, v8, v9, v10, YOLO11).
- R: auto-label gambar ini. "Semua BARU": hanya yang belum berlabel. "Ulang AUTO": yang belum direview.
- Confidence minimum: rendah = lebih banyak box (termasuk yang salah), tinggi = lebih sedikit. Awali 0.25.
- imgsz: ukuran gambar saat diproses. Lebih besar membantu objek kecil, tapi lebih lambat. Umumnya 640.
Hasil auto-label selalu perlu diperiksa."""),
("Ekspor dataset", """PENGATURAN
- Folder keluaran: tempat dataset dibuat.
- Persen validasi: porsi gambar untuk menguji model, tidak dipakai melatih. Umumnya 20.
- Hanya REVIEWED: disarankan, agar label yang salah tidak ikut dipelajari.
- Metode split val:
  Per video (seimbang) menjaga tiap kelas ada di validasi.
  Per video (acak) memisahkan video utuh.
  Acak per gambar tidak disarankan untuk frame video: gambar mirip bocor ke validasi.

FORMAT
- YOLO: untuk training di aplikasi ini (hasilkan data.yaml). Pilih ini bila ragu.
- Darknet: YOLOv3/v4. COCO: YOLOX, RT-DETR, Detectron2. VOC: TensorFlow Object Detection.
Subfolder format yang sudah ada akan dihapus dan dibuat ulang (ada konfirmasi)."""),
("Training", """PILIHAN CEPAT (tombol di jendela Training)
- Cepat: uji coba, memastikan dataset benar.
- Seimbang: titik awal yang umum.
- Akurat: epoch lebih banyak, lebih lama.

PARAMETER
- Model dasar: bobot awal. Pakai best.pt Anda untuk melanjutkan, atau pilih versi YOLO untuk mulai baru.
  Ukuran n < s < m < l < x: makin besar makin akurat, tapi lambat dan butuh memori.
- data.yaml: hasil ekspor format YOLO.
- Epochs: berapa kali seluruh data dipelajari.
- imgsz: ukuran gambar latih (kelipatan 32), umumnya 640.
- Batch: gambar per langkah. Turunkan (8, 4) bila "out of memory". -1 = otomatis di GPU.
- lr0: laju belajar awal. Kecil (0.0005) untuk fine-tune. Diabaikan bila optimizer = auto.
- Optimizer: auto, AdamW, SGD, atau Adam. Bila ragu pilih auto atau AdamW.
- Freeze: jumlah layer awal yang dibekukan. 10 = backbone; berguna bila data sedikit.
- Device: kosong = otomatis, 0 = GPU pertama, cpu = tanpa GPU.
- Folder project / Nama run: lokasi hasil (weights/best.pt).
- Workers: proses pemuat data. 0-2 aman di Windows.
- Patience: berhenti bila tidak membaik selama N epoch.

Setelah selesai klik "Pakai bobot terbaik untuk auto-label".
Model v5 asli otomatis dilatih dengan train.py YOLOv5 v7.0."""),
("Evaluasi", """Membandingkan model A (lama) dan B (baru) pada data validasi yang sama.
- data.yaml: pakai split val dari ekspor. Gambar val tidak boleh pernah dipakai melatih kedua model.
- Confidence: ambang untuk menghitung benar (TP), salah deteksi (FP), dan terlewat (FN).
- Precision tinggi = jarang salah deteksi. Recall tinggi = jarang terlewat.
- mAP50 dan mAP50-95: skor gabungan, makin tinggi makin baik.
Gambar bermasalah bisa dibuka untuk dikoreksi. Belum tersedia untuk model v5 asli."""),
("Export model", """Mengubah .pt ke format untuk perangkat lain. Belum tersedia untuk model v5 asli.

FORMAT
- ONNX: paling umum. TensorRT: NVIDIA/Jetson, harus dibangun di perangkat tujuan.
- OpenVINO: Intel. TFLite: Android. NCNN: ARM. CoreML: Apple.

PENGATURAN
- imgsz: samakan dengan saat training.
- FP16 (half): lebih cepat dan kecil, butuh GPU.
- Dynamic axes: ukuran input bisa berubah (ONNX).
- Simplify: merapikan graf ONNX, biarkan aktif.
- INT8: paling kecil, akurasi bisa turun, butuh data.yaml untuk kalibrasi."""),
("Tes video", """Pilih model, lalu file video atau kamera live, lalu Mulai.
- Space: jeda. Esc: berhenti. S: simpan frame ke dataset.
- Confidence: ambang tampil. IoU NMS: ambang menghapus box tumpang tindih.
- Maks deteksi: batas jumlah box. Proses tiap N frame: menaikkan N meringankan komputer.
- Kelas: kosong = semua. NMS lintas kelas: satu objek tidak dapat dua kelas.
Simpan frame yang salah dideteksi, koreksi labelnya, lalu latih ulang."""),
("Masalah umum", """- Model gagal dimuat: untuk v5 asli, pasang "Dukungan YOLOv5 asli" di launcher.
- CUDA out of memory: turunkan batch, imgsz, atau pakai model lebih kecil.
- GPU tidak terpakai: di launcher pilih PyTorch otomatis lalu pasang ulang; periksa driver NVIDIA.
- Auto-label kosong: turunkan confidence, pastikan modelnya benar.
- Nama kelas tertukar: buka Urutan kelas (Ctrl+K) dan samakan dengan model."""),
]

TRAIN_PRESETS = {  # nama: (epochs, batch, patience, optimizer, lr0, freeze)
    "Cepat": ("10", "8", "5", "auto", "0.0005", "0"),
    "Seimbang": ("50", "16", "30", "AdamW", "0.0005", "0"),
    "Akurat": ("150", "16", "50", "auto", "0.0005", "0"),
}
TRAIN_TIPS = {
    "model": "Bobot awal training", "data": "File data.yaml hasil ekspor YOLO",
    "epochs": "Berapa kali seluruh data dipelajari", "imgsz": "Ukuran gambar latih, umumnya 640",
    "batch": "Turunkan bila memori habis", "lr0": "Laju belajar awal, diabaikan bila optimizer auto",
    "optimizer": "Bila ragu pilih auto", "freeze": "10 = bekukan backbone, untuk data sedikit",
    "device": "Kosong = otomatis", "project": "Folder hasil", "name": "Nama folder run",
    "workers": "0-2 aman di Windows", "patience": "Berhenti bila tidak membaik",
}


def image_size(path):
    """Ukuran gambar setelah orientasi EXIF (sama dengan yang dipakai saat labeling)."""
    with Image.open(path) as im:
        w, h = im.size
        try:
            o = im.getexif().get(0x0112)
        except Exception:
            o = None
    if o in (5, 6, 7, 8):
        w, h = h, w
    return w, h


def put_file(src, dst):
    """Hardlink bila bisa (hemat disk, cepat), kalau gagal salin biasa."""
    try:
        os.link(src, dst)
    except Exception:
        shutil.copy2(src, dst)


def script_file(script):
    """Tulis skrip ke file sementara dengan guard __main__ (aman untuk multiprocessing Windows)."""
    body = "if __name__ == '__main__':\n" + textwrap.indent(script, "    ")
    fd, path = tempfile.mkstemp(suffix=".py", prefix="yolo_job_")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(body)
    return path


HELP_TEXT = """PINTASAN KEYBOARD
  Shift+Del     hapus gambar (pilih banyak: Ctrl/Shift+klik, Ctrl+A)
  Ctrl+Shift+Z  pulihkan gambar terhapus
  Ctrl+K        urutan kelas & preset

Navigasi
  A / Left / PageUp     Gambar sebelumnya
  D / Right / PageDown  Gambar berikutnya
  Space / Enter         Tandai REVIEWED lalu lompat ke gambar BELUM reviewed berikutnya
  N                     Loncat ke gambar berikutnya yang belum reviewed
  B                     Background: hapus semua box, tandai reviewed, lanjut

Auto-label
  R                     Auto-label ulang gambar ini (menggantikan box)
  C                     Salin box dari gambar sebelumnya ke gambar ini

Edit box (mouse)
  Drag di area kosong   Gambar box baru (kelas aktif)
  Klik box              Pilih box; drag untuk geser
  Drag sudut box        Ubah ukuran
  Tab / Shift+Tab       Pilih box berikutnya / sebelumnya
  1 - 9                 Ubah kelas box terpilih + jadikan kelas aktif
  Delete / X / Backspace  Hapus box terpilih
  Ctrl+Delete           Hapus semua box
  Ctrl+Z                Undo
  Ctrl+S                Simpan sekarang (otomatis tersimpan saat pindah gambar)

Tampilan
  Scroll mouse          Zoom di posisi kursor
  Drag klik tengah/kanan  Geser (pan)
  F / 0                 Fit ke jendela
  + / -                 Zoom in / out
  H                     Sembunyikan / tampilkan box
  G                     Garis bantu crosshair on/off
  Esc                   Batalkan proses batch

Tes video (Model > Tes deteksi video)
  Space                 Pause / lanjut video
  S                     Simpan frame ini ke dataset (beserta prediksi sebagai label AUTO)
  Slider                Loncat ke frame tertentu; slider confidence berlaku langsung
  [ dan ]               Kurangi / naikkan kecepatan putar (0,25x - 4x)
  Sumber 'Kamera live'  Deteksi real-time dari webcam / kamera USB / URL RTSP (S tetap menyimpan frame)

CATATAN
  Box garis putus-putus = tebakan model yang belum Anda sentuh.
  Box garis penuh       = sudah Anda buat/ubah.
  Mengubah apa pun otomatis menandai gambar sebagai REVIEWED.
  Gambar BARU yang ditekan Space tanpa box = background (label kosong).
"""


# --------------------------------------------------------------------------
# Util label YOLO
# --------------------------------------------------------------------------
def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def read_label_file(path, iw, ih):
    boxes = []
    try:
        with open(path, "r") as f:
            for line in f:
                p = line.split()
                if len(p) < 5 or len(p) > 6:   # >6 = polygon segmentasi, tidak didukung
                    continue
                try:
                    c = int(float(p[0]))
                    xc, yc, w, h = [float(v) for v in p[1:5]]
                except ValueError:
                    continue
                boxes.append({"cls": c,
                              "x1": (xc - w / 2) * iw, "y1": (yc - h / 2) * ih,
                              "x2": (xc + w / 2) * iw, "y2": (yc + h / 2) * ih,
                              "conf": None})
    except (IOError, OSError):
        pass
    return boxes


def write_label_file(path, boxes, iw, ih):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for b in boxes:
            x1 = min(max(min(b["x1"], b["x2"]), 0), iw)
            x2 = min(max(max(b["x1"], b["x2"]), 0), iw)
            y1 = min(max(min(b["y1"], b["y2"]), 0), ih)
            y2 = min(max(max(b["y1"], b["y2"]), 0), ih)
            if x2 - x1 <= 0 or y2 - y1 <= 0:
                continue
            f.write("%d %.6f %.6f %.6f %.6f\n" % (
                b["cls"], (x1 + x2) / 2 / iw, (y1 + y2) / 2 / ih,
                (x2 - x1) / iw, (y2 - y1) / ih))
    os.replace(tmp, path)


def count_label_lines(path):
    try:
        with open(path, "r") as f:
            return sum(1 for l in f if len(l.split()) >= 5)
    except (IOError, OSError):
        return 0


def video_group(name):
    """'rekaman1_000120.jpg' -> 'rekaman1' (kunci grup untuk split per video)."""
    stem = os.path.splitext(name)[0]
    m = re.match(r"^(.*)_\d+$", stem)
    return m.group(1) if m else stem


# --------------------------------------------------------------------------
# Aplikasi
# --------------------------------------------------------------------------
SPLIT_MODES = [
    ("balanced", "Per video, seimbang per kelas (disarankan)"),
    ("video", "Per video, acak"),
    ("random", "Acak per gambar (risiko bocor antar frame mirip)"),
]


class Tip:
    """Tooltip sederhana: tampil bila kursor diam di widget beberapa saat."""

    def __init__(self, widget, text_fn):
        self.w = widget
        self.fn = text_fn
        self.tw = None
        self.job = None
        widget.bind("<Enter>", self.enter, add="+")
        widget.bind("<Leave>", self.leave, add="+")
        widget.bind("<ButtonPress>", self.leave, add="+")

    def enter(self, e=None):
        self.job = self.w.after(450, self.show)

    def show(self):
        t = self.fn()
        if not t or self.tw is not None:
            return
        x = self.w.winfo_rootx() + 12
        y = self.w.winfo_rooty() + self.w.winfo_height() + 4
        self.tw = tk.Toplevel(self.w)
        self.tw.wm_overrideredirect(True)
        self.tw.wm_geometry("+%d+%d" % (x, y))
        tk.Label(self.tw, text=t, bg="#ffffe0", fg="#000000", relief="solid", borderwidth=1,
                 justify="left", wraplength=700, padx=5, pady=3).pack()

    def leave(self, e=None):
        if self.job is not None:
            try:
                self.w.after_cancel(self.job)
            except Exception:
                pass
            self.job = None
        if self.tw is not None:
            try:
                self.tw.destroy()
            except Exception:
                pass
            self.tw = None


def fit_text(text, font, px):
    """Potong di tengah dengan '...' agar muat dalam px piksel."""
    if px <= 0 or font.measure(text) <= px:
        return text
    for keep in range(len(text) - 1, 3, -1):
        h = keep // 2
        cand = text[:h] + "\u2026" + text[len(text) - (keep - h):]
        if font.measure(cand) <= px:
            return cand
    return "\u2026"


def fit_path(p, font, px):
    """Ringkas path panjang: pertahankan drive/akar dan folder paling akhir."""
    if font.measure(p) <= px:
        return p
    sep = "\\" if "\\" in p else "/"
    parts = re.split(r"[\\/]", p)
    head = parts[0]
    for k in range(len(parts) - 1, 0, -1):
        cand = head + sep + "\u2026" + sep + sep.join(parts[-k:])
        if font.measure(cand) <= px:
            return cand
    return fit_text(p, font, px)


class PathPicker(ttk.Frame):
    """Pemilih file/folder yang ramah path panjang.
    Baris 1 = NAMA file (tebal, ada tanda ada/tidak), baris 2 = lokasi folder yang diringkas.
    Tooltip menampilkan path lengkap; tombol v: riwayat terbaru, ketik path, salin, buka lokasi."""
    KINDS = {
        "model": ("Pilih bobot YOLO (.pt)", [("PyTorch", "*.pt"), ("Semua", "*.*")]),
        "yaml": ("Pilih data.yaml", [("YAML", "*.yaml *.yml"), ("Semua", "*.*")]),
        "video": ("Pilih video", [("Video", "*.mp4 *.avi *.mov *.mkv *.m4v *.webm *.mpg"), ("Semua", "*.*")]),
        "any": ("Pilih file", [("Semua", "*.*")]),
        "dir": ("Pilih folder", None),
    }

    def __init__(self, parent, var, kind="any", app=None, width=560, must_exist=True):
        ttk.Frame.__init__(self, parent, width=width, height=46)
        self.pack_propagate(False)
        self.var = var
        self.kind = kind
        self.app = app
        self.must_exist = must_exist
        self.req_w = width
        base = tkfont.nametofont("TkDefaultFont")
        self.f_norm = base.copy()
        self.f_bold = base.copy()
        self.f_bold.configure(weight="bold")

        right = ttk.Frame(self)
        right.pack(side="right", padx=(6, 0))
        ttk.Button(right, text="Pilih...", command=self.pick, takefocus=0).pack(side="left")
        self.mb = ttk.Menubutton(right, text="\u25be", width=2, takefocus=0)
        self.mb.pack(side="left", padx=(2, 0))
        self.menu = tk.Menu(self.mb, tearoff=0, postcommand=self.build_menu)
        self.mb["menu"] = self.menu

        left = ttk.Frame(self)
        left.pack(side="left", fill="both", expand=True)
        self.name_lbl = ttk.Label(left, font=self.f_bold, anchor="w")
        self.name_lbl.pack(fill="x")
        self.dir_lbl = ttk.Label(left, font=self.f_norm, foreground="#777777", anchor="w")
        self.dir_lbl.pack(fill="x")
        for wdg in (self.name_lbl, self.dir_lbl):
            Tip(wdg, lambda: self.var.get().strip())
            wdg.bind("<Double-Button-1>", lambda e: self.pick())

        self.var.trace_add("write", lambda *a: self.refresh())
        self.bind("<Configure>", lambda e: self.refresh())
        self.refresh()

    # ----------------------------------------------------------- tampilan
    def refresh(self):
        try:
            if not self.winfo_exists():
                return
            p = self.var.get().strip().strip('"')
            w = self.winfo_width()
            px = max((w if w > 1 else self.req_w) - 120, 120)
            if not p:
                self.name_lbl.config(text="(belum dipilih)", foreground="#999999")
                self.dir_lbl.config(text="Klik Pilih... (atau klik dua kali di sini)")
                return
            clean = p.rstrip("\\/") or p
            name = os.path.basename(clean) or clean
            folder = os.path.dirname(clean) or "(folder saat ini)"
            exists = os.path.exists(p)
            if exists:
                mark, col, note = "\u2713 ", "#1a8f3a", ""
            elif self.must_exist:
                mark, col, note = "\u2717 ", "#c0392b", "   - tidak ditemukan"
            else:
                mark, col, note = "+ ", "#0a84ff", "   - belum ada, akan dibuat"
            self.name_lbl.config(text=mark + fit_text(name, self.f_bold, px - 20), foreground=col)
            self.dir_lbl.config(text=fit_path(folder, self.f_norm, px - self.f_norm.measure(note)) + note)
        except tk.TclError:
            pass

    # ------------------------------------------------------------- aksi
    def recent(self):
        if not self.app:
            return []
        return list((self.app.cfg.get("recent") or {}).get(self.kind) or [])

    def set(self, p):
        self.var.set(p)
        if self.app and p:
            rec = self.app.cfg.setdefault("recent", {})
            lst = [x for x in rec.get(self.kind, []) if x != p]
            rec[self.kind] = ([p] + lst)[:8]
            try:
                self.app.save_cfg()
            except Exception:
                pass

    def pick(self):
        title, types = self.KINDS[self.kind]
        cur = self.var.get().strip().strip('"')
        init = None
        if cur:
            d = cur if os.path.isdir(cur) else os.path.dirname(cur)
            if d and os.path.isdir(d):
                init = d
        if init is None:
            for r in self.recent():
                d = r if os.path.isdir(r) else os.path.dirname(r)
                if d and os.path.isdir(d):
                    init = d
                    break
        if init is None and self.app:
            init = self.app.img_dir or self.app.cfg.get("last_dir") or None
        top = self.winfo_toplevel()
        if self.kind == "dir":
            p = filedialog.askdirectory(parent=top, title=title, initialdir=init)
        else:
            p = filedialog.askopenfilename(parent=top, title=title, filetypes=types, initialdir=init)
        if p:
            self.set(os.path.normpath(p))

    def build_menu(self):
        m = self.menu
        m.delete(0, "end")
        rec = [r for r in self.recent() if os.path.exists(r)]
        if rec:
            m.add_command(label="Terbaru:", state="disabled")
            for r in rec:
                c = r.rstrip("\\/") or r
                m.add_command(label="%s     [%s]" % (os.path.basename(c) or c,
                                                      fit_path(os.path.dirname(c), self.f_norm, 320)),
                              command=lambda x=r: self.set(x))
            m.add_separator()
        m.add_command(label="Ketik / tempel path manual...", command=self.manual)
        m.add_command(label="Salin path ke clipboard", command=self.copy)
        m.add_command(label="Buka lokasi di file manager", command=self.reveal)
        m.add_command(label="Kosongkan", command=lambda: self.var.set(""))

    def manual(self):
        top = self.winfo_toplevel()
        t = simpledialog.askstring("Path", "Ketik atau tempel path lengkap:",
                                   initialvalue=self.var.get(), parent=top)
        if t is not None:
            self.set(t.strip().strip('"'))

    def copy(self):
        p = self.var.get().strip()
        if p:
            top = self.winfo_toplevel()
            top.clipboard_clear()
            top.clipboard_append(p)

    def reveal(self):
        p = self.var.get().strip().strip('"')
        if not p:
            return
        d = p if os.path.isdir(p) else os.path.dirname(p)
        try:
            if sys.platform.startswith("win"):
                if os.path.isfile(p):
                    subprocess.Popen(["explorer", "/select,", os.path.normpath(p)])
                elif d and os.path.isdir(d):
                    os.startfile(d)
            elif sys.platform == "darwin":
                subprocess.Popen(["open", d])
            else:
                subprocess.Popen(["xdg-open", d])
        except Exception as ex:
            messagebox.showerror("Buka lokasi", str(ex), parent=self.winfo_toplevel())


class ResourceMonitor(ttk.Frame):
    """Grafik real-time: CPU, RAM sistem, dan memori proses (training + worker-nya)."""
    N = 90          # jumlah titik riwayat (1 titik = 1 detik)

    def __init__(self, parent, get_proc=None, height=130):
        ttk.Frame.__init__(self, parent)
        self.get_proc = get_proc
        self.cpu = [0.0] * self.N
        self.ram = [0.0] * self.N
        self.prc = [0.0] * self.N
        self.cv = tk.Canvas(self, height=height, bg="#111", highlightthickness=0)
        self.cv.pack(fill="x")
        self.info = tk.StringVar()
        self.lbl = ttk.Label(self, textvariable=self.info)
        self.lbl.pack(anchor="w")
        try:
            import psutil
            self.ps = psutil
            psutil.cpu_percent(None)
        except ImportError:
            self.ps = None
            self.info.set("Grafik resource butuh psutil:  pip install psutil")
            return
        self.after(500, self.tick)

    def tick(self):
        if not self.winfo_exists():
            return
        ps = self.ps
        cpu = ps.cpu_percent(None)
        vm = ps.virtual_memory()
        try:
            sw = ps.swap_memory()
        except Exception:
            sw = None
        pbytes = 0
        proc = self.get_proc() if self.get_proc else None
        if proc is not None and proc.poll() is None:
            try:
                p = ps.Process(proc.pid)
                for q in [p] + p.children(recursive=True):
                    try:
                        pbytes += q.memory_info().rss
                    except Exception:
                        pass
            except Exception:
                pass
        for arr, v in ((self.cpu, cpu), (self.ram, vm.percent), (self.prc, pbytes / float(vm.total) * 100.0)):
            arr.append(v)
            del arr[0]
        self.draw(cpu, vm, sw, pbytes)
        self.after(1000, self.tick)

    def draw(self, cpu, vm, sw, pbytes):
        c = self.cv
        c.delete("all")
        w = max(c.winfo_width(), 200)
        h = max(c.winfo_height(), 60)
        top = 22
        ph = h - top - 4
        for g in (25, 50, 75, 100):
            y = top + ph * (1 - g / 100.0)
            c.create_line(0, y, w, y, fill="#2a2a2a")
            c.create_text(w - 3, y, text="%d%%" % g, anchor="se", fill="#555", font=("TkDefaultFont", 7))
        step = w / float(self.N - 1)
        for arr, col in ((self.cpu, "#30d158"), (self.ram, "#ff9f0a"), (self.prc, "#0a84ff")):
            pts = []
            for i, v in enumerate(arr):
                pts += [i * step, top + ph * (1 - min(max(v, 0.0), 100.0) / 100.0)]
            c.create_line(*pts, fill=col, width=2)
        gb = 1024.0 ** 3
        f = ("TkDefaultFont", 9, "bold")
        c.create_text(6, 4, anchor="nw", fill="#30d158", font=f, text="CPU %d%%" % cpu)
        c.create_text(100, 4, anchor="nw", fill="#ff9f0a", font=f,
                      text="RAM %d%% (%.1f / %.1f GB)" % (vm.percent, vm.used / gb, vm.total / gb))
        c.create_text(330, 4, anchor="nw", fill="#0a84ff", font=f,
                      text="Proses job: %.1f GB" % (pbytes / gb) if pbytes else "Proses job: -")
        txt = "Pagefile/swap terpakai: %d%%" % sw.percent if sw else ""
        warn = vm.percent >= 90 or (sw is not None and sw.percent >= 90)
        if warn:
            txt = "PERINGATAN: memori hampir penuh - turunkan batch/workers atau tutup program lain.   " + txt
        self.info.set(txt)
        self.lbl.config(foreground="#c0392b" if warn else "#666666")


class VideoTestWindow:
    """Uji deteksi pada video. Frame menarik/bermasalah bisa disimpan langsung ke dataset yang sedang dibuka."""

    def __init__(self, app):
        import cv2
        self.cv2 = cv2
        self.app = app
        self.win = w = tk.Toplevel(app.root)
        w.title("Tes deteksi video")
        w.geometry("1100x860")
        w.minsize(800, 560)
        self.q = queue.Queue(maxsize=2)
        self.thread = None
        self.stop = False
        self.pause = False
        self.closed = False
        self.seek = None
        self.conf = float(app.conf_var.get())
        self.photo = None
        self.dragging = False
        self.video = ""
        self.last = None          # (frame_bgr_asli, index, daftar box)
        self.saved = 0
        self.v_model = tk.StringVar(value=app.model_path)
        self.v_video = tk.StringVar(value=app.cfg.get("test_video", ""))
        self.v_imgsz = tk.StringVar(value=str(app.get_imgsz()))
        self.v_device = tk.StringVar(value="")
        self.v_rec = tk.BooleanVar(value=False)
        self.v_lbl = tk.BooleanVar(value=True)
        sv = app.cfg.get("vt", {})
        self.v_maxdet = tk.StringVar(value=str(sv.get("maxdet", 300)))
        self.v_classes = tk.StringVar(value=sv.get("classes", ""))
        self.v_stride = tk.StringVar(value=str(sv.get("stride", 1)))
        self.v_lw = tk.StringVar(value=str(sv.get("lw", 0)))
        self.v_realtime = tk.BooleanVar(value=sv.get("realtime", False))
        self.v_loop = tk.BooleanVar(value=sv.get("loop", False))
        self.v_labels = tk.BooleanVar(value=sv.get("labels", True))
        self.v_confshow = tk.BooleanVar(value=sv.get("confshow", True))
        self.v_agn = tk.BooleanVar(value=sv.get("agnostic", False))
        self.names_var = tk.StringVar(value="")
        self.v_drop = tk.BooleanVar(value=sv.get("drop", True))
        self.v_src = tk.StringVar(value=app.cfg.get("vt_src", "file"))
        self.v_cam = tk.StringVar(value=app.cfg.get("vt_cam", "0"))
        self.v_res = tk.StringVar(value=app.cfg.get("vt_res", "Auto"))
        self.is_live = False
        self.v_speed = tk.StringVar(value=self.speed_label(float(sv.get("speed", 1.0))))
        # nilai "live" berupa tipe biasa (thread worker tidak boleh menyentuh variabel Tk)
        self.live = {"iou": float(sv.get("iou", 0.7)), "maxdet": 300, "stride": 1, "lw": 0,
                     "classes": "", "realtime": False, "loop": False, "labels": True,
                     "confshow": True, "agnostic": False, "drop": True,
                     "speed": float(sv.get("speed", 1.0))}
        self.build()
        for v in (self.v_maxdet, self.v_classes, self.v_stride, self.v_lw, self.v_realtime,
                  self.v_loop, self.v_labels, self.v_confshow, self.v_agn, self.v_drop):
            v.trace_add("write", lambda *a: self.sync())
        self.sync()
        w.bind("<space>", self.key(self.toggle_pause))
        w.bind("<Escape>", self.key(self.stop_run))
        w.bind("<s>", self.key(self.save_frame))
        w.bind("<bracketleft>", self.key(lambda: self.speed_step(-1)))
        w.bind("<bracketright>", self.key(lambda: self.speed_step(1)))
        w.protocol("WM_DELETE_WINDOW", self.close)
        self.poll()

    def key(self, fn):
        def h(e):
            if isinstance(self.win.focus_get(), (tk.Entry, ttk.Entry)):
                return
            fn()
            return "break"
        return h

    def build(self):
        w = self.win
        top = ttk.Frame(w, padding=8)
        top.pack(fill="x")
        top.columnconfigure(1, weight=1)
        ttk.Label(top, text="Model (.pt):").grid(row=0, column=0, sticky="w")
        PathPicker(top, self.v_model, "model", self.app, width=700).grid(row=0, column=1, sticky="we", padx=4, pady=2)
        ttk.Label(top, text="Video:").grid(row=1, column=0, sticky="w", pady=3)
        PathPicker(top, self.v_video, "video", self.app, width=700).grid(row=1, column=1, sticky="we", padx=4, pady=2)

        src = ttk.Frame(w, padding=(8, 2, 8, 4))
        src.pack(fill="x")
        ttk.Label(src, text="Sumber:").pack(side="left")
        ttk.Radiobutton(src, text="File video", value="file", variable=self.v_src).pack(side="left", padx=6)
        ttk.Radiobutton(src, text="Kamera live", value="cam", variable=self.v_src).pack(side="left")
        ttk.Label(src, text="Indeks / URL (0, 1, rtsp://...):").pack(side="left", padx=(12, 2))
        ttk.Entry(src, textvariable=self.v_cam, width=26).pack(side="left")
        ttk.Label(src, text="Resolusi:").pack(side="left", padx=(10, 2))
        ttk.Combobox(src, textvariable=self.v_res, values=["Auto", "640x480", "1280x720", "1920x1080"],
                     width=10, state="readonly").pack(side="left")
        ttk.Button(src, text="Cari kamera", command=self.find_cams, takefocus=0).pack(side="left", padx=8)

        opt = ttk.Frame(w, padding=(8, 0))
        opt.pack(fill="x")
        ttk.Label(opt, text="Confidence:").pack(side="left")
        self.conf_scale = tk.Scale(opt, from_=0.05, to=0.95, resolution=0.01, orient="horizontal",
                                   length=180, showvalue=False, command=self.on_conf, takefocus=0)
        self.conf_scale.pack(side="left", padx=4)
        self.conf_scale.set(self.conf)
        self.conf_lbl = ttk.Label(opt, text="%.2f" % self.conf, width=5)
        self.conf_lbl.pack(side="left")
        ttk.Label(opt, text="imgsz:").pack(side="left", padx=(12, 2))
        ttk.Entry(opt, textvariable=self.v_imgsz, width=6).pack(side="left")
        ttk.Label(opt, text="device:").pack(side="left", padx=(12, 2))
        ttk.Entry(opt, textvariable=self.v_device, width=6).pack(side="left")
        ttk.Checkbutton(opt, text="Rekam video hasil", variable=self.v_rec).pack(side="left", padx=12)

        adv = ttk.LabelFrame(w, text="Pengaturan lanjutan (berlaku langsung saat video berjalan)", padding=6)
        adv.pack(fill="x", padx=8, pady=(8, 0))
        r1 = ttk.Frame(adv)
        r1.pack(fill="x")
        ttk.Label(r1, text="IoU NMS:").pack(side="left")
        self.iou_scale = tk.Scale(r1, from_=0.1, to=0.95, resolution=0.01, orient="horizontal",
                                  length=130, command=self.on_iou, takefocus=0)
        self.iou_scale.pack(side="left", padx=4)
        self.iou_scale.set(self.live["iou"])
        ttk.Label(r1, text="Maks deteksi:").pack(side="left", padx=(10, 2))
        ttk.Entry(r1, textvariable=self.v_maxdet, width=5).pack(side="left")
        ttk.Label(r1, text="Proses tiap N frame:").pack(side="left", padx=(10, 2))
        ttk.Entry(r1, textvariable=self.v_stride, width=4).pack(side="left")
        ttk.Label(r1, text="Kelas (ID/nama, koma; kosong = semua):").pack(side="left", padx=(10, 2))
        ttk.Entry(r1, textvariable=self.v_classes, width=16).pack(side="left")
        r2 = ttk.Frame(adv)
        r2.pack(fill="x", pady=(4, 0))
        ttk.Checkbutton(r2, text="NMS lintas kelas", variable=self.v_agn).pack(side="left")
        ttk.Checkbutton(r2, text="Tampilkan label", variable=self.v_labels).pack(side="left", padx=8)
        ttk.Checkbutton(r2, text="Tampilkan confidence", variable=self.v_confshow).pack(side="left")
        ttk.Label(r2, text="Tebal garis (0 = otomatis):").pack(side="left", padx=(10, 2))
        ttk.Entry(r2, textvariable=self.v_lw, width=3).pack(side="left")
        r3 = ttk.Frame(adv)
        r3.pack(fill="x", pady=(4, 0))
        ttk.Checkbutton(r3, text="Putar sesuai waktu (aktifkan pengatur kecepatan)",
                        variable=self.v_realtime).pack(side="left")
        ttk.Checkbutton(r3, text="Lewati frame bila CPU tertinggal", variable=self.v_drop).pack(side="left", padx=10)
        ttk.Checkbutton(r3, text="Ulangi (loop)", variable=self.v_loop).pack(side="left")
        ttk.Button(r2, text="Reset", command=self.reset_adv, takefocus=0).pack(side="right")
        ttk.Label(adv, textvariable=self.names_var, foreground="#666", wraplength=1000).pack(anchor="w", pady=(4, 0))

        bar = ttk.Frame(w, padding=8)
        bar.pack(fill="x")
        self.btn_start = ttk.Button(bar, text="\u25b6 Mulai", command=self.start_run, takefocus=0)
        self.btn_start.pack(side="left")
        self.btn_pause = ttk.Button(bar, text="Pause (Space)", command=self.toggle_pause,
                                    state="disabled", takefocus=0)
        self.btn_pause.pack(side="left", padx=4)
        self.btn_stop = ttk.Button(bar, text="Stop (Esc)", command=self.stop_run,
                                   state="disabled", takefocus=0)
        self.btn_stop.pack(side="left")
        ttk.Label(bar, text="Kecepatan:").pack(side="left", padx=(14, 2))
        ttk.Button(bar, text="\u2212", width=2, command=lambda: self.speed_step(-1), takefocus=0).pack(side="left")
        self.cb_speed = ttk.Combobox(bar, textvariable=self.v_speed, width=6, justify="center",
                                     values=[self.speed_label(x) for x in self.SPEEDS])
        self.cb_speed.pack(side="left", padx=2)
        self.cb_speed.bind("<<ComboboxSelected>>", self._speed_pick)
        self.cb_speed.bind("<Return>", self._speed_pick)
        ttk.Button(bar, text="+", width=2, command=lambda: self.speed_step(1), takefocus=0).pack(side="left")
        self.seek_var = tk.DoubleVar(value=0)
        self.seekbar = ttk.Scale(bar, from_=0, to=1, variable=self.seek_var, takefocus=0)
        self.seekbar.pack(side="left", fill="x", expand=True, padx=12)
        self.seekbar.bind("<ButtonPress-1>", lambda e: setattr(self, "dragging", True))
        self.seekbar.bind("<ButtonRelease-1>", self.on_seek_release)

        sv = ttk.Frame(w, padding=(8, 0))
        sv.pack(fill="x")
        ttk.Button(sv, text="Simpan frame ini ke dataset (S)", command=self.save_frame,
                   style="Accent.TButton", takefocus=0).pack(side="left")
        ttk.Checkbutton(sv, text="Sertakan hasil prediksi sebagai label AUTO", variable=self.v_lbl).pack(side="left", padx=10)
        self.saved_var = tk.StringVar(value="Tersimpan ke dataset: 0 frame")
        ttk.Label(sv, textvariable=self.saved_var, foreground="#0a5").pack(side="left", padx=10)
        self.app.help_button(sv, "Tes video").pack(side="right")

        self.canvas = tk.Canvas(w, bg="#111", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, pady=(6, 0))
        self.status = tk.StringVar(value="Pilih model dan video, lalu klik Mulai.")
        self.counts = tk.StringVar(value="")
        ttk.Label(w, textvariable=self.status).pack(anchor="w", padx=8, pady=(4, 0))
        ttk.Label(w, textvariable=self.counts, foreground="#0a5").pack(anchor="w", padx=8, pady=(0, 6))

    def browse(self, var, types):
        p = filedialog.askopenfilename(parent=self.win, filetypes=types,
                                       initialdir=os.path.dirname(var.get()) if var.get() else None)
        if p:
            var.set(p)

    def on_conf(self, v):
        self.conf = float(v)          # dibaca langsung oleh thread worker (live)
        self.conf_lbl.config(text="%.2f" % self.conf)

    def on_seek_release(self, e):
        self.dragging = False
        if self.thread and self.thread.is_alive() and not self.is_live:
            self.seek = int(self.seek_var.get())

    # ------------------------------------------------------------- kontrol
    def start_run(self):
        if self.thread and self.thread.is_alive():
            return
        model, video = self.v_model.get().strip(), self.v_video.get().strip()
        cam = None
        if self.v_src.get() == "cam":
            if not os.path.exists(model):
                messagebox.showerror("Input", "File model tidak ditemukan.", parent=self.win)
                return
            txt = self.v_cam.get().strip() or "0"
            res = self.v_res.get()
            try:
                wh = tuple(int(x) for x in res.split("x")) if "x" in res else (0, 0)
            except ValueError:
                wh = (0, 0)
            cam = {"src": int(txt) if txt.isdigit() else txt, "w": wh[0], "h": wh[1]}
            video = "cam%s_%s" % (txt if txt.isdigit() else "net", time.strftime("%y%m%d_%H%M%S"))
        elif not os.path.exists(model) or not os.path.exists(video):
            messagebox.showerror("Input", "File model atau video tidak ditemukan.", parent=self.win)
            return
        try:
            imgsz = int(self.v_imgsz.get())
        except ValueError:
            messagebox.showerror("Input", "imgsz harus angka.", parent=self.win)
            return
        self.video = video
        self.is_live = cam is not None
        self.seekbar.state(["disabled"] if self.is_live else ["!disabled"])
        self.stop = False
        self.pause = False
        self.seek = None
        self.last = None
        self.btn_start.config(state="disabled")
        self.btn_pause.config(state="normal", text="Pause (Space)")
        self.btn_stop.config(state="normal")
        self.status.set("Memuat model...")
        self.counts.set("")
        args = (model, video, imgsz, self.v_device.get().strip() or None, self.v_rec.get(), cam)
        self.thread = threading.Thread(target=self.worker, args=args, daemon=True)
        self.thread.start()

    def toggle_pause(self):
        if not (self.thread and self.thread.is_alive()):
            return
        self.pause = not self.pause
        self.btn_pause.config(text="Lanjut (Space)" if self.pause else "Pause (Space)")

    def stop_run(self):
        self.stop = True

    def put(self, item):
        try:
            self.q.put_nowait(item)
        except queue.Full:
            pass

    def find_cams(self):
        if self.thread and self.thread.is_alive():
            messagebox.showinfo("Cari kamera", "Hentikan proses yang berjalan dulu.", parent=self.win)
            return
        cv2 = self.cv2
        self.status.set("Mencari kamera (indeks 0-4)...")
        self.win.config(cursor="watch")
        self.win.update_idletasks()
        found = []
        for i in range(5):
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(i)
            try:
                if cap.isOpened():
                    ok, _ = cap.read()
                    if ok:
                        found.append(i)
            finally:
                cap.release()
        self.win.config(cursor="")
        if found:
            self.v_src.set("cam")
            if self.v_cam.get().strip() not in [str(i) for i in found]:
                self.v_cam.set(str(found[0]))
            self.status.set("Kamera ditemukan pada indeks: %s" % ", ".join(str(i) for i in found))
        else:
            self.status.set("Tidak ada kamera ditemukan. Tutup aplikasi lain yang memakai kamera, atau isi URL stream.")

    SPEEDS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0)

    @staticmethod
    def speed_label(v):
        return ("%g" % v).replace(".", ",") + "x"

    def on_speed(self):
        try:
            v = float(self.v_speed.get().replace(",", ".").strip().rstrip("xX"))
        except ValueError:
            return
        self.live["speed"] = min(max(v, 0.1), 8.0)
        if not self.v_realtime.get():
            self.v_realtime.set(True)      # mengatur kecepatan = mode putar sesuai waktu

    def _speed_pick(self, e=None):
        self.on_speed()
        self.canvas.focus_set()

    def speed_step(self, d):
        sp = list(self.SPEEDS)
        i = min(range(len(sp)), key=lambda k: abs(sp[k] - self.live["speed"]))
        i = min(max(i + d, 0), len(sp) - 1)
        self.v_speed.set(self.speed_label(sp[i]))
        self.on_speed()

    def on_iou(self, v):
        self.live["iou"] = float(v)

    def sync(self):
        L = self.live
        for key, var, lo, hi in (("maxdet", self.v_maxdet, 1, 3000), ("stride", self.v_stride, 1, 300),
                                 ("lw", self.v_lw, 0, 20)):
            try:
                L[key] = min(max(int(var.get()), lo), hi)
            except Exception:
                pass            # isian belum valid: pakai nilai sebelumnya
        L["classes"] = self.v_classes.get().strip()
        for key, var in (("realtime", self.v_realtime), ("loop", self.v_loop), ("labels", self.v_labels),
                         ("confshow", self.v_confshow), ("agnostic", self.v_agn), ("drop", self.v_drop)):
            L[key] = bool(var.get())

    def reset_adv(self):
        self.iou_scale.set(0.7)
        self.v_speed.set("1x")
        self.live["speed"] = 1.0
        self.v_maxdet.set("300")
        self.v_classes.set("")
        self.v_stride.set("1")
        self.v_lw.set("0")
        for v, d in ((self.v_realtime, False), (self.v_loop, False), (self.v_labels, True),
                     (self.v_confshow, True), (self.v_agn, False), (self.v_drop, True)):
            v.set(d)

    @staticmethod
    def parse_classes(text, nm):
        """'0,merah' -> [0, id_merah]; kosong/tidak valid -> None (semua kelas)."""
        if not text:
            return None
        low = {str(v).lower(): int(k) for k, v in nm.items()}
        out = []
        for t in text.replace(";", ",").split(","):
            t = t.strip().lower()
            if not t:
                continue
            if t.isdigit() and int(t) in nm:
                out.append(int(t))
            elif t in low:
                out.append(low[t])
        return out or None

    def worker(self, model_path, video, imgsz, device, rec, cam=None):
        cv2 = self.cv2
        live = cam is not None
        writer = None
        cap = None
        reader = None
        lock = threading.Lock()
        holder = {"f": None, "n": 0, "ok": True}
        out_path = ""
        try:
            from ultralytics import YOLO
            model = load_model(model_path)
            names = model.names
            nm = names if isinstance(names, dict) else {i: n for i, n in enumerate(names)}
            self.q.put(("names", ",  ".join("%s = %s" % (k, v) for k, v in sorted(nm.items()))))
            if live:
                if isinstance(cam["src"], int) and os.name == "nt":
                    cap = cv2.VideoCapture(cam["src"], cv2.CAP_DSHOW)
                else:
                    cap = cv2.VideoCapture(cam["src"])
                if cam["w"] and cam["h"]:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam["w"])
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam["h"])
                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass
            else:
                cap = cv2.VideoCapture(video)
            if not cap.isOpened():
                raise RuntimeError("Kamera/stream tidak bisa dibuka. Tutup aplikasi lain yang memakai kamera "
                                   "atau coba indeks lain (tombol Cari kamera)." if live else "Video tidak bisa dibuka.")
            total = 0 if live else int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            if rec and not live:
                out_path = os.path.splitext(video)[0] + "_deteksi.mp4"
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))
            self.q.put(("init", total, live))

            if live:
                # Thread pembaca: selalu simpan frame TERBARU agar deteksi tidak tertinggal (tanpa antrean lag)
                def grab_loop():
                    while not self.stop and holder["ok"]:
                        ok, fr = cap.read()
                        if not ok:
                            holder["ok"] = False
                            break
                        with lock:
                            holder["f"] = fr
                            holder["n"] += 1
                reader = threading.Thread(target=grab_loop, daemon=True)
                reader.start()

            idx = 0
            last_n = 0
            n_frames = n_det = n_boxes = 0
            max_conf = 0.0
            totals = {}
            t_prev = time.time()
            fps = 0.0
            cached_txt, cached_cls = None, None
            read_since_loop = False
            anchor = None           # (waktu_dinding, nomor_frame) acuan jam putar
            anchor_speed = None
            while not self.stop:
                L = self.live
                seeked = False
                skipped = 0
                stride = 1
                if live:
                    if self.pause:
                        time.sleep(0.03)
                        continue
                    with lock:
                        frame, n = holder["f"], holder["n"]
                    if frame is None or n == last_n:
                        if not holder["ok"]:
                            if last_n == 0:
                                raise RuntimeError("Kamera tidak mengirim gambar.")
                            break
                        time.sleep(0.005)
                        continue
                    last_n = n
                    idx = n
                    if rec and writer is None:
                        fh, fw = frame.shape[:2]
                        rec_dir = os.path.join(os.path.expanduser("~"), "Videos")
                        if not os.path.isdir(rec_dir):
                            rec_dir = os.path.expanduser("~")
                        out_path = os.path.join(rec_dir, video + "_deteksi.mp4")
                        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (fw, fh))
                else:
                    if self.seek is not None:
                        idx = max(0, min(self.seek, max(total - 1, 0)))
                        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                        self.seek = None
                        seeked = True
                        anchor = None
                    if self.pause and not seeked:
                        anchor = None
                        time.sleep(0.03)
                        continue
                    if L["realtime"] and not seeked:
                        sp = L["speed"]
                        if anchor is None or sp != anchor_speed:
                            anchor = (time.time(), idx)
                            anchor_speed = sp
                        target = anchor[1] + (time.time() - anchor[0]) * src_fps * sp
                        if idx > target:                    # terlalu cepat: tunggu
                            time.sleep(min((idx - target) / (src_fps * sp), 0.05))
                            continue
                        if L["drop"]:                       # tertinggal: lewati frame agar tetap sesuai waktu
                            nskip = min(int(target - idx), 120)
                            while skipped < nskip and cap.grab():
                                skipped += 1
                            idx += skipped
                    ok, frame = cap.read()
                    if not ok:
                        if L["loop"] and read_since_loop and not self.stop:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            idx = 0
                            anchor = None
                            read_since_loop = False
                            continue
                        break
                    read_since_loop = True
                    stride = L["stride"]
                    for _ in range(stride - 1):         # lewati frame (hemat CPU)
                        if not cap.grab():
                            break
                raw = frame.copy()
                if L["classes"] != cached_txt:
                    cached_txt = L["classes"]
                    cached_cls = self.parse_classes(cached_txt, nm)
                r = model.predict(frame, conf=self.conf, iou=L["iou"], max_det=L["maxdet"],
                                  classes=cached_cls, agnostic_nms=L["agnostic"],
                                  imgsz=imgsz, verbose=False, device=device)[0]
                plotted = r.plot(line_width=(L["lw"] or None), labels=L["labels"], conf=L["confshow"])
                cur = {}
                boxes = []
                if r.boxes is not None and len(r.boxes):
                    xyxy = r.boxes.xyxy.cpu().numpy()
                    cls = r.boxes.cls.int().tolist()
                    cfs = r.boxes.conf.tolist()
                    for (x1, y1, x2, y2), c, cf in zip(xyxy, cls, cfs):
                        name = str(nm.get(c, c))
                        cur[name] = cur.get(name, 0) + 1
                        totals[name] = totals.get(name, 0) + 1
                        max_conf = max(max_conf, cf)
                        boxes.append({"cls": int(c), "x1": float(x1), "y1": float(y1),
                                      "x2": float(x2), "y2": float(y2), "conf": float(cf)})
                if not seeked:
                    n_frames += 1
                    n_boxes += len(boxes)
                    n_det += 1 if boxes else 0
                    if writer is not None:
                        for _ in range(min(stride + skipped, 60)):     # jaga durasi video hasil tetap sama
                            writer.write(plotted)
                now = time.time()
                dt = now - t_prev
                t_prev = now
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt
                self.put(("frame", cv2.cvtColor(plotted, cv2.COLOR_BGR2RGB), idx, total, fps, cur, raw, boxes))
                if not live:
                    idx += stride
            self.q.put(("done", {"frames": n_frames, "det": n_det, "boxes": n_boxes,
                                 "max_conf": max_conf, "totals": totals, "out": out_path}))
        except Exception as ex:
            self.q.put(("err", "%s: %s" % (type(ex).__name__, ex)))
        finally:
            holder["ok"] = False
            if reader is not None:
                reader.join(timeout=1.0)
            if writer is not None:
                writer.release()
            if cap is not None:
                cap.release()

    # ---------------------------------------------------------------- loop
    def poll(self):
        if self.closed:
            return
        last = None
        try:
            while True:
                m = self.q.get_nowait()
                if m[0] == "frame":
                    last = m
                else:
                    if last is not None:
                        self.show_frame(last)
                        last = None
                    self.handle(m)
        except queue.Empty:
            pass
        if last is not None:
            self.show_frame(last)
        self.win.after(30, self.poll)

    def handle(self, m):
        if m[0] == "init":
            self.seekbar.config(to=max(1, m[1] - 1))
        elif m[0] == "names":
            self.names_var.set("Kelas model:  " + m[1])
        elif m[0] == "err":
            self.reset_buttons()
            self.status.set("Error")
            messagebox.showerror("Gagal", m[1], parent=self.win)
        elif m[0] == "done":
            self.reset_buttons()
            s = m[1]
            pct = 100.0 * s["det"] / s["frames"] if s["frames"] else 0.0
            self.status.set("Selesai. %d frame, %d frame ada deteksi (%.1f%%), total %d box, conf tertinggi %.2f." % (
                s["frames"], s["det"], pct, s["boxes"], s["max_conf"]))
            if s["totals"]:
                self.counts.set("Total per kelas: " + ", ".join("%s=%d" % kv for kv in sorted(s["totals"].items())))
            if s["out"]:
                messagebox.showinfo("Video disimpan", s["out"], parent=self.win)

    def reset_buttons(self):
        self.seekbar.state(["!disabled"])
        self.btn_start.config(state="normal")
        self.btn_pause.config(state="disabled", text="Pause (Space)")
        self.btn_stop.config(state="disabled")

    def show_frame(self, m):
        _, rgb, idx, total, fps, cur, raw, boxes = m
        self.last = (raw, idx, boxes)
        cw, ch = max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)
        h, w = rgb.shape[:2]
        sc = min(cw / float(w), ch / float(h))
        im = Image.fromarray(rgb).resize((max(1, int(w * sc)), max(1, int(h * sc))), Image.BILINEAR)
        self.photo = ImageTk.PhotoImage(im)
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self.photo)
        if not self.dragging:
            self.seek_var.set(idx)
        tail = "   [PAUSE]" if self.pause else ""
        if self.is_live:
            self.status.set("LIVE   |   %.1f FPS   |   box: %d   |   conf >= %.2f%s" % (
                fps, len(boxes), self.conf, tail))
        else:
            self.status.set("Frame %d/%d   |   %.1f FPS   |   box: %d   |   conf >= %.2f%s%s" % (
                idx + 1, total, fps, len(boxes), self.conf,
                ("   |   kecepatan " + self.v_speed.get()) if self.live["realtime"] else "", tail))
        self.counts.set("Frame ini: " + (", ".join("%s=%d" % kv for kv in sorted(cur.items())) or "tidak ada deteksi"))

    # --------------------------------------------------- simpan ke dataset
    def save_frame(self):
        app = self.app
        if self.last is None:
            return
        if not app.img_dir:
            messagebox.showinfo("Simpan frame", "Buka folder gambar dataset dulu di jendela utama\n"
                                "(File > Buka folder gambar...).", parent=self.win)
            return
        if app.busy:
            messagebox.showinfo("Simpan frame", "Tunggu proses di jendela utama selesai.", parent=self.win)
            return
        raw, idx, boxes = self.last
        stem = os.path.splitext(os.path.basename(self.video))[0]
        name = "%s_%06d.jpg" % (stem, idx)     # pola sama dengan ekstrak frame -> split per video tetap jalan
        path = os.path.join(app.img_dir, name)
        if os.path.exists(path):
            self.saved_var.set("Frame %d sudah ada di dataset (dilewati)." % idx)
            return
        ok, buf = self.cv2.imencode(".jpg", raw, [self.cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            return
        buf.tofile(path)
        if self.v_lbl.get():
            h, w = raw.shape[:2]
            for b in boxes:
                app.ensure_class(b["cls"])
            write_label_file(app.label_path(name), boxes, w, h)
            confs = [b["conf"] for b in boxes]
            app.state[name] = {"s": "auto", "n": len(boxes), "mc": min(confs) if confs else None}
            app.state_dirty = True
        self.saved += 1
        self.saved_var.set("Tersimpan ke dataset: %d frame (terakhir: %s)" % (self.saved, name))

    def close(self):
        self.stop = True
        self.closed = True
        app = self.app
        app.cfg["test_video"] = self.v_video.get().strip()
        app.cfg["vt"] = dict(self.live)
        app.cfg["vt_src"] = self.v_src.get()
        app.cfg["vt_cam"] = self.v_cam.get().strip()
        app.cfg["vt_res"] = self.v_res.get()
        try:
            app.save_cfg()
        except Exception:
            pass
        try:
            self.win.destroy()
        except Exception:
            pass
        if self.saved and app.img_dir and not app.busy:
            app.save_state()
            app.open_folder(app.img_dir)
            app.set_msg("%d frame dari tes video ditambahkan ke dataset (lihat filter AUTO / Belum dilabel)." % self.saved)


class App:
    def __init__(self, root):
        self.root = root
        root.title("YOLO Auto-Labeler")
        root.geometry("1400x850")
        root.minsize(1000, 600)

        self.cfg = self.load_cfg()
        self.img_dir = None
        self.lbl_dir = None
        self.root_dir = None
        self.files = []
        self.state = {}          # nama -> {"s": "auto"/"rev", "n": int, "mc": float|None}
        self.visible = []        # index ke self.files sesuai filter
        self.vis_pos = {}
        self.pos = -1
        self.cur = -1
        self.img = None
        self.photo = None
        self.boxes = []
        self.sel = -1
        self.undo = []
        self.dirty = False
        self.pending = None
        self.state_dirty = False
        self.classes = ["flare"]
        self.classes_user = False
        self.cur_cls = 0
        self.model = None
        self.model_path = self.cfg.get("model", "")
        self.busy = False
        self.cancel = False
        self.scale = 1.0
        self.ox = 0.0
        self.oy = 0.0
        self.autofit = True
        self.drag = None
        self.pan = None
        self.hide = False
        self.cross = True
        self.q = queue.Queue()
        self.batch_targets = set()
        self.prog_val = 0
        self.last_yaml = ""
        self.tw = None
        self.tlog = None
        self.tproc = None
        self.train_best = ""
        self.fail_info = {}
        self.jobs = {}
        self.job_seq = 0
        self.eval_data = []
        self.export_path = ""
        self._exp_i = 0
        self.vt = None

        self.build_ui()
        self.bind_events()
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(80, self.poll)

    # ---------------------------------------------------------------- config
    def load_cfg(self):
        self.trash_stack = []
        self.chord = False
        try:
            with open(CFG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def save_cfg(self):
        try:
            self.cfg.update({"model": self.model_path,
                             "conf": float(self.conf_var.get()),
                             "imgsz": self.imgsz_var.get(),
                             "last_dir": self.img_dir or self.cfg.get("last_dir", "")})
            with open(CFG_PATH, "w", encoding="utf-8") as f:
                json.dump(self.cfg, f, indent=1)
        except Exception:
            pass

    # -------------------------------------------------------------------- UI
    def build_ui(self):
        r = self.root
        self.build_menu()

        # --- toolbar atas
        ttk.Style().configure("Accent.TButton", font=("TkDefaultFont", 10, "bold"))
        tb = ttk.Frame(r, padding=(6, 4))
        tb.pack(fill="x", side="top")

        if sys.platform.startswith("linux"):
            ttk.Style().theme_use("clam")
        ttk.Style().configure("TButton", padding=(8, 4))
        flow = ttk.Frame(r, padding=(6, 6, 6, 0))
        flow.pack(fill="x", side="top", before=tb)
        for text, fn, tip in (
                ("1. Buka folder", self.open_folder, "Pilih folder berisi gambar (Ctrl+O)"),
                ("Ekstrak video", self.extract_frames, "Ubah video menjadi gambar"),
                ("2. Auto-label", lambda: self.batch_auto("none"), "Label semua gambar BARU dengan model"),
                ("3. Ekspor dataset", self.export_dialog, "Buat dataset untuk training"),
                ("4. Training", self.train_dialog, "Latih model"),
                ("? Buku panduan", self.show_manual, "Penjelasan semua fitur (F1)")):
            btn = ttk.Button(flow, text=text, command=fn, takefocus=0)
            btn.pack(side="left", padx=2)
            Tip(btn, lambda t=tip: t)

        def act(fn):   # kembalikan fokus ke kanvas agar Space tidak menekan tombol
            return lambda: (fn(), self.canvas.focus_set())
        for text, fn, style in (("\u25c0 Sebelumnya", self.prev_img, "TButton"),
                                ("Berikutnya \u25b6", self.next_img, "TButton"),
                                ("Belum direview (N)", self.next_unreviewed, "TButton"),
                                ("\u2713 Reviewed + Lanjut (Space)", self.review_next, "Accent.TButton"),
                                ("Background (B)", self.background_next, "TButton"),
                                ("|", None, None),
                                ("Undo", self.undo_cmd, "TButton"),
                                ("Fit (F)", self.fit, "TButton"),
                                ("Sembunyikan box (H)", self.toggle_hide, "TButton"),
                                ("|", None, None),
                                ("Tes video", self.video_test_dialog, "TButton")):
            if fn is None:
                ttk.Separator(tb, orient="vertical").pack(side="left", fill="y", padx=6)
            else:
                ttk.Button(tb, text=text, command=act(fn), style=style,
                           takefocus=0).pack(side="left", padx=2)

        main = ttk.Frame(r)
        main.pack(fill="both", expand=True)
        main.columnconfigure(1, weight=1)
        main.rowconfigure(0, weight=1)

        # --- kiri: daftar file
        left = ttk.Frame(main, width=280)
        left.grid(row=0, column=0, sticky="ns")
        left.pack_propagate(False)
        self.filter_var = tk.StringVar(value=FILTERS[0][1])
        cb = ttk.Combobox(left, textvariable=self.filter_var, state="readonly",
                          values=[f[1] for f in FILTERS])
        cb.pack(fill="x", padx=4, pady=4)
        cb.bind("<<ComboboxSelected>>", self.on_filter)
        lf = ttk.Frame(left)
        lf.pack(fill="both", expand=True, padx=4)
        self.lb = tk.Listbox(lf, activestyle="none", exportselection=False, takefocus=0, selectmode="extended")
        sb = ttk.Scrollbar(lf, command=self.lb.yview)
        self.lb.config(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.lb.pack(side="left", fill="both", expand=True)
        self.lb.bind("<<ListboxSelect>>", self.on_list_select)
        ttk.Button(left, text="Hapus gambar terpilih", command=self.delete_images,
                   takefocus=0).pack(fill="x", padx=4, pady=(4, 0))
        self.rev_prog = ttk.Progressbar(left, mode="determinate")
        self.rev_prog.pack(fill="x", padx=6, pady=(4, 0))
        self.count_var = tk.StringVar()
        ttk.Label(left, textvariable=self.count_var, wraplength=270).pack(anchor="w", padx=6, pady=3)

        # --- tengah: kanvas
        self.canvas = tk.Canvas(main, bg="#1e1e1e", highlightthickness=0, cursor="crosshair")
        self.canvas.grid(row=0, column=1, sticky="nsew")

        # --- kanan: panel
        right = ttk.Frame(main, width=250)
        right.grid(row=0, column=2, sticky="ns")
        right.pack_propagate(False)

        fc = ttk.LabelFrame(right, text="Kelas  (tombol 1-9 = index 0-8)")
        fc.pack(fill="x", padx=4, pady=4)
        self.cls_lb = tk.Listbox(fc, height=6, exportselection=False, takefocus=0, activestyle="none")
        self.cls_lb.pack(fill="x", padx=4, pady=4)
        self.cls_lb.bind("<<ListboxSelect>>", self.on_class_select)
        ttk.Button(fc, text="Edit kelas...", command=self.edit_classes, takefocus=0).pack(padx=4, pady=(0, 4))

        fb = ttk.LabelFrame(right, text="Box di gambar ini")
        fb.pack(fill="both", expand=True, padx=4, pady=4)
        self.box_lb = tk.Listbox(fb, height=8, exportselection=False, takefocus=0, activestyle="none")
        self.box_lb.pack(fill="both", expand=True, padx=4, pady=4)
        self.box_lb.bind("<<ListboxSelect>>", self.on_box_select)

        fa = ttk.LabelFrame(right, text="Auto-label")
        fa.pack(fill="x", padx=4, pady=4)
        self.conf_var = tk.DoubleVar(value=float(self.cfg.get("conf", 0.25)))
        ttk.Label(fa, text="Confidence minimum (rendah = lebih banyak box):").pack(anchor="w", padx=4)
        tk.Scale(fa, from_=0.05, to=0.95, resolution=0.01, orient="horizontal",
                 variable=self.conf_var, takefocus=0).pack(fill="x", padx=4)
        row = ttk.Frame(fa)
        row.pack(fill="x", padx=4, pady=2)
        ttk.Label(row, text="imgsz:").pack(side="left")
        self.imgsz_var = tk.StringVar(value=str(self.cfg.get("imgsz", "640")))
        ttk.Entry(row, textvariable=self.imgsz_var, width=7).pack(side="left", padx=4)
        ttk.Button(fa, text="Auto-label gambar ini", command=self.auto_current, takefocus=0).pack(fill="x", padx=4, pady=2)
        ttk.Button(fa, text="Auto-label semua BARU", command=lambda: self.batch_auto("none"), takefocus=0).pack(fill="x", padx=4, pady=2)
        ttk.Button(fa, text="Auto-label ulang semua AUTO", command=lambda: self.batch_auto("auto"), takefocus=0).pack(fill="x", padx=4, pady=2)

        # --- bawah: status
        bot = ttk.Frame(r)
        bot.pack(fill="x", side="bottom")
        bot.columnconfigure(0, weight=1)
        self.info_var = tk.StringVar(value="Buka folder gambar: File > Buka folder gambar...  (Ctrl+O)")
        ttk.Label(bot, textvariable=self.info_var).grid(row=0, column=0, sticky="w", padx=6)
        self.prog = ttk.Progressbar(bot, length=220, mode="determinate")
        self.prog.grid(row=0, column=1, padx=4)
        self.btn_cancel = ttk.Button(bot, text="Batal (Esc)", command=self.cancel_job, takefocus=0)
        self.btn_cancel.grid(row=0, column=2, padx=4)
        self.prog.grid_remove()
        self.btn_cancel.grid_remove()
        self.msg_var = tk.StringVar()
        ttk.Label(bot, textvariable=self.msg_var, foreground="#0a5").grid(row=0, column=3, padx=8)
        self.mouse_var = tk.StringVar()
        ttk.Label(bot, textvariable=self.mouse_var, width=16).grid(row=0, column=4, padx=6)

        self.refresh_class_list()

    def build_menu(self):
        mb = tk.Menu(self.root)
        m = tk.Menu(mb, tearoff=0)
        m.add_command(label="Buka folder gambar...", accelerator="Ctrl+O", command=self.open_folder)
        m.add_command(label="Ekstrak frame dari video...", command=self.extract_frames)
        m.add_separator()
        m.add_command(label="Simpan", command=self.save_now)
        m.add_command(label="Ekspor dataset (YOLO / Darknet / COCO / VOC)...", command=self.export_dialog)
        m.add_separator()
        m.add_command(label="Keluar", command=self.on_close)
        mb.add_cascade(label="File", menu=m)

        m = tk.Menu(mb, tearoff=0)
        m.add_command(label="Pilih model (.pt)...", command=self.choose_model)
        m.add_command(label="Auto-label gambar ini", command=self.auto_current)
        m.add_command(label="Auto-label semua yang BARU", command=lambda: self.batch_auto("none"))
        m.add_command(label="Auto-label ulang semua yang AUTO", command=lambda: self.batch_auto("auto"))
        m.add_separator()
        m.add_command(label="Training...", command=self.train_dialog)
        m.add_command(label="Evaluasi model (bandingkan lama vs baru)...", command=self.eval_dialog)
        m.add_command(label="Export model (ONNX, TensorRT, TFLite, ...)...", command=self.export_model_dialog)
        m.add_separator()
        m.add_command(label="Tes deteksi video...", command=self.video_test_dialog)
        mb.add_cascade(label="Model", menu=m)

        m = tk.Menu(mb, tearoff=0)
        m.add_command(label="Undo", command=self.undo_cmd)
        m.add_command(label="Hapus box terpilih", command=self.delete_selected)
        m.add_command(label="Hapus semua box", command=self.clear_boxes)
        m.add_command(label="Salin box dari gambar sebelumnya", command=self.copy_prev)
        m.add_separator()
        m.add_command(label="Edit kelas...", command=self.edit_classes)
        m.add_command(label="Urutan kelas & preset...", command=self.class_order_dialog)
        m.add_separator()
        m.add_command(label="Hapus gambar terpilih", command=self.delete_images)
        m.add_command(label="Pulihkan gambar terhapus", command=self.restore_images)
        mb.add_cascade(label="Edit", menu=m)

        m = tk.Menu(mb, tearoff=0)
        m.add_command(label="Buku panduan", accelerator="F1", command=self.show_manual)
        if os.environ.get("YOLO_LAUNCHER"):
            m.add_command(label="Pasang ulang / ganti library...", command=self.open_setup)
        m.add_command(label="Pintasan keyboard", command=self.show_help)
        m.add_command(label="Atur shortcut...", command=self.shortcut_dialog)
        mb.add_cascade(label="Bantuan", menu=m)
        self.root.config(menu=mb)

    def bind_events(self):
        c = self.canvas
        c.bind("<ButtonPress-1>", self.on_press)
        c.bind("<B1-Motion>", self.on_drag)
        c.bind("<ButtonRelease-1>", self.on_release)
        for b in (2, 3):
            c.bind("<ButtonPress-%d>" % b, self.on_pan_start)
            c.bind("<B%d-Motion>" % b, self.on_pan)
        c.bind("<Motion>", self.on_motion)
        c.bind("<Leave>", lambda e: self.canvas.delete("xh"))
        c.bind("<MouseWheel>", self.on_wheel)
        c.bind("<Button-4>", self.on_wheel)
        c.bind("<Button-5>", self.on_wheel)
        c.bind("<Configure>", self.on_resize)
        self.root.bind("<Key>", self.on_key)
        self.root.bind_all("<F1>", lambda e: self.show_manual())
        self.root.bind("<Control-o>", lambda e: self.open_folder())

    # ------------------------------------------------------------ util kecil
    def set_msg(self, text):
        self.msg_var.set(text)

    def cname(self, c):
        return self.classes[c] if 0 <= c < len(self.classes) else "class%d" % c

    def ensure_class(self, c):
        changed = False
        while len(self.classes) <= c:
            self.classes.append("class%d" % len(self.classes))
            changed = True
        if changed:
            self.refresh_class_list()

    def refresh_class_list(self):
        self.cls_lb.delete(0, "end")
        for i, n in enumerate(self.classes):
            self.cls_lb.insert("end", "%d: %s" % (i, n))
            self.cls_lb.itemconfig(i, fg=PALETTE[i % len(PALETTE)])
        self.sync_class_sel()

    def sync_class_sel(self):
        self.cls_lb.selection_clear(0, "end")
        if 0 <= self.cur_cls < len(self.classes):
            self.cls_lb.selection_set(self.cur_cls)

    def get_imgsz(self):
        try:
            v = int(self.imgsz_var.get())
        except ValueError:
            v = 640
        return max(32, int(round(v / 32.0)) * 32)

    def label_path(self, name):
        return os.path.join(self.lbl_dir, os.path.splitext(name)[0] + ".txt")

    def state_path(self):
        return os.path.join(self.lbl_dir, "_labeler_state.json")

    def to_img(self, cx, cy):
        return (cx - self.ox) / self.scale, (cy - self.oy) / self.scale

    def to_cv(self, x, y):
        return self.ox + x * self.scale, self.oy + y * self.scale

    # ---------------------------------------------------------- buka folder
    def open_folder(self, d=None):
        if self.busy:
            return
        if d is None:
            d = filedialog.askdirectory(title="Pilih folder gambar",
                                        initialdir=self.cfg.get("last_dir") or os.path.expanduser("~"))
        if not d:
            return
        files = sorted([f for f in os.listdir(d) if f.lower().endswith(IMG_EXT)], key=natural_key)
        if not files:
            messagebox.showinfo("Kosong", "Tidak ada gambar (%s) di folder itu." % ", ".join(IMG_EXT))
            return
        if self.img_dir:
            self.save_current()
            self.save_state()

        norm = os.path.normpath(d)
        parts = norm.split(os.sep)
        if "images" in parts:
            idx = len(parts) - 1 - parts[::-1].index("images")
            lp = parts[:]
            lp[idx] = "labels"
            self.lbl_dir = os.sep.join(lp)
            self.root_dir = os.sep.join(parts[:idx]) or os.sep
        else:
            self.lbl_dir = os.path.join(norm, "labels")
            self.root_dir = norm
        self.img_dir = norm
        os.makedirs(self.lbl_dir, exist_ok=True)
        self.files = files

        self.load_classes()
        self.state = {}
        try:
            with open(self.state_path(), "r", encoding="utf-8") as f:
                self.state = json.load(f).get("files", {})
        except Exception:
            self.state = {}
        fs = set(files)
        self.state = {k: v for k, v in self.state.items() if k in fs}
        for name in files:
            lp = self.label_path(name)
            if not os.path.exists(lp):
                self.state.pop(name, None)
            elif name not in self.state:
                # label sudah ada (impor) tapi belum diverifikasi di aplikasi ini
                self.state[name] = {"s": "auto", "n": count_label_lines(lp), "mc": None}
        self.state_dirty = True

        self.filter_var.set(FILTERS[0][1])
        self.visible = self.compute_visible()
        self.fill_list()
        self.update_counts()
        first = 0
        for i, name in enumerate(files):
            st = self.state.get(name)
            if not st or st["s"] != "rev":
                first = i
                break
        self.root.update_idletasks()
        self.show_pos(self.vis_pos.get(first, 0))
        self.canvas.focus_set()
        self.root.title("YOLO Auto-Labeler - %s" % self.img_dir)
        self.set_msg("%d gambar dimuat. Label di: %s" % (len(files), self.lbl_dir))
        self.save_cfg()

    def load_classes(self):
        self.classes_user = False
        cp = os.path.join(self.root_dir, "classes.txt")
        names = None
        if os.path.exists(cp):
            try:
                with open(cp, "r", encoding="utf-8") as f:
                    names = [l.strip() for l in f if l.strip()]
            except Exception:
                names = None
        if not names:
            yp = os.path.join(self.root_dir, "data.yaml")
            if os.path.exists(yp):
                try:
                    import yaml
                    with open(yp, "r", encoding="utf-8") as f:
                        y = yaml.safe_load(f)
                    n = y.get("names")
                    if isinstance(n, dict):
                        names = [str(n[k]) for k in sorted(n, key=lambda z: int(z))]
                    elif isinstance(n, list):
                        names = [str(x) for x in n]
                except Exception:
                    names = None
        if names:
            self.classes = names
            self.classes_user = True
        elif self.model is not None:
            self.adopt_model_names()
        else:
            self.classes = ["flare"]
        self.cur_cls = 0
        self.refresh_class_list()

    def save_classes(self):
        if not self.root_dir:
            return
        try:
            with open(os.path.join(self.root_dir, "classes.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(self.classes) + "\n")
        except Exception:
            pass

    def save_state(self):
        if not self.lbl_dir or not self.state_dirty:
            return
        try:
            tmp = self.state_path() + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"files": self.state}, f)
            os.replace(tmp, self.state_path())
            self.state_dirty = False
        except Exception as ex:
            self.set_msg("Gagal simpan state: %s" % ex)

    # ------------------------------------------------------- daftar & filter
    def filter_key(self):
        v = self.filter_var.get()
        for k, label in FILTERS:
            if label == v:
                return k
        return "all"

    def matches_filter(self, i):
        """Apakah gambar ke-i (index self.files) masih cocok dengan filter aktif."""
        key = self.filter_key()
        name = self.files[i]
        if key == "fail":
            return name in self.fail_info
        st = self.state.get(name)
        s_ = st["s"] if st else "none"
        n = st["n"] if st else 0
        return (key == "all"
                or (key == "none" and s_ == "none")
                or (key in ("auto", "auto_low") and s_ == "auto")
                or (key == "auto_empty" and s_ == "auto" and n == 0)
                or (key == "rev" and s_ == "rev")
                or (key == "rev_empty" and s_ == "rev" and n == 0))

    def compute_visible(self):
        key = self.filter_key()
        if key == "fail":
            lst = [(sum(self.fail_info[n][1:]), i) for i, n in enumerate(self.files) if n in self.fail_info]
            lst.sort(key=lambda t: (-t[0], t[1]))
            return [i for _, i in lst]
        out = [i for i in range(len(self.files)) if self.matches_filter(i)]
        if key == "auto_low":
            def k(i):
                mc = self.state[self.files[i]].get("mc")
                return (mc is None, mc if mc is not None else 0, i)
            out.sort(key=k)
        return out

    def item_text(self, full):
        name = self.files[full]
        st = self.state.get(name)
        s = st["s"] if st else "none"
        t = "%s %s" % (STATUS_MARK[s], name)
        if st:
            t += "  [%d]" % st["n"]
        return t, STATUS_FG[s]

    def fill_list(self):
        self.vis_pos = {f: i for i, f in enumerate(self.visible)}
        self.lb.delete(0, "end")
        for i, full in enumerate(self.visible):
            t, fg = self.item_text(full)
            self.lb.insert("end", t)
            self.lb.itemconfig(i, fg=fg)

    def refresh_item(self, full):
        p = self.vis_pos.get(full)
        if p is None:
            return
        t, fg = self.item_text(full)
        sel = self.lb.selection_includes(p)
        self.lb.delete(p)
        self.lb.insert(p, t)
        self.lb.itemconfig(p, fg=fg)
        if sel:
            self.lb.selection_set(p)

    def sync_list(self):
        self.lb.selection_clear(0, "end")
        if 0 <= self.pos < len(self.visible):
            self.lb.selection_set(self.pos)
            self.lb.selection_anchor(self.pos)
            self.lb.update_idletasks()
            self.lb.see(self.pos)

    def update_counts(self):
        r = a = 0
        for name in self.files:
            st = self.state.get(name)
            if st:
                if st["s"] == "rev":
                    r += 1
                else:
                    a += 1
        t = len(self.files)
        self.rev_prog.configure(maximum=max(1, t), value=r)
        self.count_var.set("Reviewed %d  |  AUTO %d  |  Baru %d   (total %d)" % (r, a, t - r - a, t))

    def on_filter(self, e=None):
        if self.busy or not self.files:
            return
        self.save_current()
        cur = self.cur
        self.visible = self.compute_visible()
        self.fill_list()
        self.show_pos(self.vis_pos.get(cur, 0))
        self.canvas.focus_set()

    def on_list_select(self, e=None):
        if self.busy:
            return
        sel = self.lb.curselection()
        if len(sel) == 1:
            self.goto_pos(sel[0])
        self.canvas.focus_set()

    # ------------------------------------------------------------- navigasi
    def goto_pos(self, p):
        if not self.visible:
            return
        self.save_current()
        self.show_pos(p)

    def show_pos(self, p):
        if not self.visible:
            self.pos = -1
            self.cur = -1
            self.img = None
            self.boxes = []
            self.sel = -1
            self.canvas.delete("all")
            self.refresh()
            return
        p = max(0, min(len(self.visible) - 1, p))
        self.pos = p
        self.cur = self.visible[p]
        self.load_current()
        self.sync_list()

    def prev_img(self):
        self.goto_pos(self.pos - 1)

    def next_img(self):
        self.goto_pos(self.pos + 1)

    def goto_unreviewed(self, start):
        """Tampilkan gambar BELUM reviewed pertama mulai dari posisi `start` (maju, lalu wrap)."""
        n = len(self.visible)
        if n == 0:
            self.show_pos(0)
            return
        for k in range(n):
            p = (start + k) % n
            st = self.state.get(self.files[self.visible[p]])
            if not st or st["s"] != "rev":
                self.show_pos(p)
                if start + k >= n:
                    self.set_msg("Akhir daftar tercapai; kembali ke gambar belum-reviewed pertama.")
                return
        self.show_pos(min(start, n - 1))
        self.set_msg("Semua gambar di daftar ini sudah reviewed.")

    def next_unreviewed(self):
        if not self.visible:
            return
        self.save_current()
        self.goto_unreviewed(self.pos + 1)

    def review_next(self):
        if self.cur < 0 or self.img is None:
            return
        cur, oldpos = self.cur, self.pos
        self.save_current(status="rev")
        # Update daftar secara inkremental (tanpa fill_list) agar scroll tidak lompat ke atas.
        if (not self.matches_filter(cur) and oldpos < len(self.visible)
                and self.visible[oldpos] == cur):
            del self.visible[oldpos]
            self.lb.delete(oldpos)
            self.vis_pos = {f: i for i, f in enumerate(self.visible)}
            start = oldpos
        else:
            start = oldpos + 1
        self.goto_unreviewed(start)

    def background_next(self):
        if self.cur < 0 or self.img is None:
            return
        self.push_undo()
        self.boxes = []
        self.sel = -1
        self.review_next()

    def toggle_hide(self):
        self.hide = not self.hide
        self.refresh()

    # ------------------------------------------------- muat / simpan gambar
    def load_current(self):
        name = self.files[self.cur]
        path = os.path.join(self.img_dir, name)
        try:
            im = Image.open(path)
            im = ImageOps.exif_transpose(im)
            im = im.convert("RGB")
        except Exception as ex:
            self.img = None
            self.boxes = []
            self.canvas.delete("all")
            self.set_msg("Gagal membuka %s: %s" % (name, ex))
            self.refresh()
            return
        self.chord = False
        self.img = im
        self.boxes = read_label_file(self.label_path(name), im.size[0], im.size[1])
        for b in self.boxes:
            self.ensure_class(b["cls"])
        self.sel = -1
        self.undo = []
        self.dirty = False
        self.pending = None
        self.fit()

    def save_current(self, status=None):
        if self.cur < 0 or self.img is None:
            return
        if not (self.dirty or status):
            return
        name = self.files[self.cur]
        iw, ih = self.img.size
        write_label_file(self.label_path(name), self.boxes, iw, ih)
        s = status or self.pending or "rev"
        confs = [b["conf"] for b in self.boxes if b.get("conf") is not None]
        mc = min(confs) if (confs and s == "auto") else None
        self.state[name] = {"s": s, "n": len(self.boxes), "mc": mc}
        self.dirty = False
        self.pending = None
        self.state_dirty = True
        self.update_counts()
        self.refresh_item(self.cur)

    def save_now(self):
        self.save_current()
        self.save_state()
        self.set_msg("Tersimpan.")

    def mark_edit(self):
        self.dirty = True
        self.pending = "rev"

    def snapshot(self):
        return [dict(b) for b in self.boxes]

    def push_undo(self):
        self.undo.append(self.snapshot())
        if len(self.undo) > UNDO_LIMIT:
            self.undo.pop(0)

    def undo_cmd(self):
        if not self.undo:
            return
        self.boxes = self.undo.pop()
        self.sel = -1
        self.mark_edit()
        self.refresh()

    # ---------------------------------------------------------- tampilan
    def fit(self):
        if self.img is None:
            return
        cw = max(self.canvas.winfo_width(), 50)
        ch = max(self.canvas.winfo_height(), 50)
        iw, ih = self.img.size
        self.scale = min(cw / float(iw), ch / float(ih))
        self.ox = (cw - iw * self.scale) / 2
        self.oy = (ch - ih * self.scale) / 2
        self.autofit = True
        self.redraw()

    def on_resize(self, e):
        if self.img is None:
            self.redraw_image()
        if self.img is not None:
            if self.autofit:
                self.fit()
            else:
                self.redraw()

    def redraw(self):
        self.redraw_image()
        self.refresh()

    def redraw_image(self):
        c = self.canvas
        c.delete("img")
        c.delete("welcome")
        if self.img is None:
            if not self.files:
                c.create_text(c.winfo_width() / 2, c.winfo_height() / 2, tags="welcome", fill="#ddd",
                              justify="center", font=("TkDefaultFont", 13),
                              text="Belum ada gambar.\n\nKlik \"1. Buka folder\" untuk mulai,\n"
                                   "atau tekan F1 untuk membuka buku panduan.")
            return
        cw, ch = c.winfo_width(), c.winfo_height()
        iw, ih = self.img.size
        s = self.scale
        x0 = max(0.0, -self.ox / s)
        y0 = max(0.0, -self.oy / s)
        x1 = min(float(iw), (cw - self.ox) / s)
        y1 = min(float(ih), (ch - self.oy) / s)
        if x1 <= x0 or y1 <= y0:
            return
        ix0, iy0 = int(x0), int(y0)
        ix1, iy1 = min(iw, int(x1) + 1), min(ih, int(y1) + 1)
        crop = self.img.crop((ix0, iy0, ix1, iy1))
        w = max(1, int(round((ix1 - ix0) * s)))
        h = max(1, int(round((iy1 - iy0) * s)))
        crop = crop.resize((w, h), Image.NEAREST if s > 4 else Image.BILINEAR)
        self.photo = ImageTk.PhotoImage(crop)
        c.create_image(self.ox + ix0 * s, self.oy + iy0 * s, anchor="nw", image=self.photo, tags="img")
        c.tag_lower("img")

    def refresh(self):
        self.redraw_overlay()
        self.update_side()
        self.update_info()

    def redraw_overlay(self):
        c = self.canvas
        c.delete("ov")
        if self.img is None or self.hide:
            return
        for i, b in enumerate(self.boxes):
            x1, y1 = self.to_cv(b["x1"], b["y1"])
            x2, y2 = self.to_cv(b["x2"], b["y2"])
            col = PALETTE[b["cls"] % len(PALETTE)]
            selected = (i == self.sel)
            dash = (5, 3) if b.get("conf") is not None else None
            c.create_rectangle(x1, y1, x2, y2, outline=col, width=3 if selected else 2, dash=dash, tags="ov")
            txt = self.cname(b["cls"])
            if b.get("conf") is not None:
                txt += " %.2f" % b["conf"]
            if y1 < 18:
                t = c.create_text(x1 + 3, y1 + 2, text=txt, anchor="nw", fill="white",
                                  font=("TkDefaultFont", 9, "bold"), tags="ov")
            else:
                t = c.create_text(x1 + 3, y1 - 2, text=txt, anchor="sw", fill="white",
                                  font=("TkDefaultFont", 9, "bold"), tags="ov")
            bb = c.bbox(t)
            if bb:
                r = c.create_rectangle(bb[0] - 2, bb[1] - 1, bb[2] + 2, bb[3] + 1, fill=col, outline=col, tags="ov")
                c.tag_lower(r, t)
            if selected:
                for hx, hy in ((x1, y1), (x2, y1), (x1, y2), (x2, y2)):
                    c.create_rectangle(hx - HANDLE, hy - HANDLE, hx + HANDLE, hy + HANDLE,
                                       fill="white", outline=col, tags="ov")

    def update_side(self):
        self.box_lb.delete(0, "end")
        for i, b in enumerate(self.boxes):
            cf = "" if b.get("conf") is None else "  %.2f" % b["conf"]
            self.box_lb.insert("end", "%d  %s%s" % (i + 1, self.cname(b["cls"]), cf))
            self.box_lb.itemconfig(i, fg=PALETTE[b["cls"] % len(PALETTE)])
        if 0 <= self.sel < len(self.boxes):
            self.box_lb.selection_set(self.sel)
            self.box_lb.see(self.sel)

    def update_info(self):
        if self.cur < 0 or self.img is None:
            if self.files:
                self.info_var.set("Tidak ada gambar pada filter ini.")
            return
        name = self.files[self.cur]
        st = self.state.get(name)
        s = st["s"] if st else "none"
        iw, ih = self.img.size
        txt = "[%d/%d]  %s   %dx%d   box: %d   status: %s   zoom %d%%" % (
            self.pos + 1, len(self.visible), name, iw, ih, len(self.boxes),
            STATUS_NAME[s], int(self.scale * 100))
        fi = self.fail_info.get(name)
        if fi:
            txt += "   eval: TP %d / FP %d / FN %d" % (fi[0], fi[1], fi[2])
        self.info_var.set(txt)

    def draw_cross(self, x, y):
        c = self.canvas
        c.delete("xh")
        if not self.cross or self.img is None:
            return
        cw, ch = c.winfo_width(), c.winfo_height()
        c.create_line(0, y, cw, y, fill="#00e5ff", dash=(2, 4), tags="xh")
        c.create_line(x, 0, x, ch, fill="#00e5ff", dash=(2, 4), tags="xh")

    # --------------------------------------------------------------- mouse
    def hit_handle(self, b, cx, cy):
        x1, y1 = self.to_cv(b["x1"], b["y1"])
        x2, y2 = self.to_cv(b["x2"], b["y2"])
        r = HANDLE + 4
        for fx, fy, px, py in ((0, 0, x1, y1), (1, 0, x2, y1), (0, 1, x1, y2), (1, 1, x2, y2)):
            if abs(cx - px) <= r and abs(cy - py) <= r:
                ax = b["x2"] if fx == 0 else b["x1"]
                ay = b["y2"] if fy == 0 else b["y1"]
                return (ax, ay)
        return None

    def on_press(self, e):
        self.canvas.focus_set()
        if self.img is None or self.busy:
            return
        ix, iy = self.to_img(e.x, e.y)
        snap = self.snapshot()
        if 0 <= self.sel < len(self.boxes):
            anchor = self.hit_handle(self.boxes[self.sel], e.x, e.y)
            if anchor:
                self.drag = {"mode": "resize", "anchor": anchor, "snap": snap, "changed": False}
                return
        best, barea = -1, None
        for i, b in enumerate(self.boxes):
            if b["x1"] <= ix <= b["x2"] and b["y1"] <= iy <= b["y2"]:
                a = (b["x2"] - b["x1"]) * (b["y2"] - b["y1"])
                if barea is None or a < barea:
                    best, barea = i, a
        if best >= 0:
            self.sel = best
            b = self.boxes[best]
            self.drag = {"mode": "move", "start": (ix, iy), "snap": snap, "changed": False,
                         "orig": (b["x1"], b["y1"], b["x2"], b["y2"])}
            self.refresh()
            return
        iw, ih = self.img.size
        self.sel = -1
        self.drag = {"mode": "draw", "start": (min(max(ix, 0), iw), min(max(iy, 0), ih)),
                     "cstart": (e.x, e.y), "snap": snap, "box": None}
        self.refresh()

    def on_drag(self, e):
        d = self.drag
        if not d or self.img is None:
            return
        iw, ih = self.img.size
        ix, iy = self.to_img(e.x, e.y)
        ix = min(max(ix, 0), iw)
        iy = min(max(iy, 0), ih)
        m = d["mode"]
        if m == "draw":
            if d["box"] is None:
                if abs(e.x - d["cstart"][0]) < 3 and abs(e.y - d["cstart"][1]) < 3:
                    return
                b = {"cls": self.cur_cls, "conf": None, "x1": 0, "y1": 0, "x2": 0, "y2": 0}
                self.boxes.append(b)
                self.sel = len(self.boxes) - 1
                d["box"] = b
            sx, sy = d["start"]
            b = d["box"]
            b["x1"], b["x2"] = min(sx, ix), max(sx, ix)
            b["y1"], b["y2"] = min(sy, iy), max(sy, iy)
        elif m == "move":
            b = self.boxes[self.sel]
            ox1, oy1, ox2, oy2 = d["orig"]
            w, h = ox2 - ox1, oy2 - oy1
            rx, ry = self.to_img(e.x, e.y)
            dx, dy = rx - d["start"][0], ry - d["start"][1]
            nx1 = min(max(ox1 + dx, 0), iw - w)
            ny1 = min(max(oy1 + dy, 0), ih - h)
            b["x1"], b["y1"], b["x2"], b["y2"] = nx1, ny1, nx1 + w, ny1 + h
            d["changed"] = True
        elif m == "resize":
            b = self.boxes[self.sel]
            ax, ay = d["anchor"]
            b["x1"], b["x2"] = min(ax, ix), max(ax, ix)
            b["y1"], b["y2"] = min(ay, iy), max(ay, iy)
            d["changed"] = True
        self.redraw_overlay()
        self.draw_cross(e.x, e.y)

    def on_release(self, e):
        d = self.drag
        self.drag = None
        if not d:
            return
        if d["mode"] == "draw":
            b = d["box"]
            if b is not None:
                too_small = ((b["x2"] - b["x1"]) * self.scale < MIN_BOX or
                             (b["y2"] - b["y1"]) * self.scale < MIN_BOX)
                if too_small:
                    self.boxes = [x for x in self.boxes if x is not b]
                    self.sel = -1
                else:
                    self.undo.append(d["snap"])
                    self.mark_edit()
        elif d["changed"]:
            self.undo.append(d["snap"])
            self.boxes[self.sel]["conf"] = None
            self.mark_edit()
        self.refresh()

    def on_motion(self, e):
        self.draw_cross(e.x, e.y)
        if self.img is not None:
            ix, iy = self.to_img(e.x, e.y)
            self.mouse_var.set("x:%d  y:%d" % (ix, iy))

    def on_pan_start(self, e):
        self.pan = (e.x, e.y, self.ox, self.oy)

    def on_pan(self, e):
        if not self.pan or self.img is None:
            return
        x, y, ox, oy = self.pan
        self.ox = ox + e.x - x
        self.oy = oy + e.y - y
        self.autofit = False
        self.redraw()

    def on_wheel(self, e):
        if self.img is None:
            return
        up = (getattr(e, "num", 0) == 4) or (getattr(e, "delta", 0) > 0)
        self.zoom_at(e.x, e.y, 1.15 if up else 1 / 1.15)

    def zoom_at(self, cx, cy, f):
        ns = min(max(self.scale * f, 0.02), 40.0)
        ix, iy = self.to_img(cx, cy)
        self.scale = ns
        self.ox = cx - ix * ns
        self.oy = cy - iy * ns
        self.autofit = False
        self.redraw()

    # ------------------------------------------------------------- keyboard
    def on_key(self, e):
        try:
            fw = self.root.focus_get()
        except Exception:
            fw = None
        if isinstance(fw, (tk.Entry, ttk.Entry, tk.Text, ttk.Combobox, tk.Spinbox)):
            return
        key = key_name(e)
        kl = key.split("+")[-1]
        if kl in MODIFIER_KEYS:
            return
        if kl == "escape":
            self.chord = False
            self.cancel_job()
            return "break"
        if self.busy:
            return "break"
        if self.chord:
            self.chord = False
            if len(kl) == 1 and kl in "0123456789":
                self.change_box_class(int(kl))
            else:
                self.set_msg("Ganti kelas dibatalkan.")
            return "break"
        keys = self.keymap()
        action = keys.get(key)
        if action is None and key.startswith("Shift+"):
            action = keys.get(kl)
        if action:
            self.run_action(action)
        elif len(kl) == 1 and kl in "123456789" and key == kl:
            self.set_class(int(kl) - 1)
        else:
            return
        return "break"

    def keymap(self):
        custom = self.cfg.get("keys", {})
        return {k: a for a, _, d in ACTIONS for k in custom.get(a, d)}

    def run_action(self, a):
        cw, ch = self.canvas.winfo_width() / 2, self.canvas.winfo_height() / 2
        {"prev": self.prev_img, "next": self.next_img, "review": self.review_next,
         "unrev": self.next_unreviewed, "auto": self.auto_current, "background": self.background_next,
         "del_box": self.delete_box, "clear_boxes": self.clear_boxes, "box_class": self.start_chord,
         "copy_prev": self.copy_prev, "fit": self.fit, "hide": self.toggle_hide,
         "cross": self.toggle_cross, "box_next": lambda: self.cycle_sel(1),
         "box_back": lambda: self.cycle_sel(-1),
         "zoom_in": lambda: self.zoom_at(cw, ch, 1.25), "zoom_out": lambda: self.zoom_at(cw, ch, 1 / 1.25),
         "del_img": self.delete_images, "restore_img": self.restore_images,
         "select_all": lambda: self.lb.selection_set(0, "end"),
         "class_order": self.class_order_dialog, "undo": self.undo_cmd, "save": self.save_now}[a]()

    def toggle_cross(self):
        self.cross = not self.cross
        self.canvas.delete("xh")

    # ------------------------------------------------------- aksi pada box
    def target_box(self):
        """Index box terpilih; bila tidak ada, box terkecil di bawah kursor."""
        if 0 <= self.sel < len(self.boxes):
            return self.sel
        x, y = self.to_img(self.root.winfo_pointerx() - self.canvas.winfo_rootx(),
                           self.root.winfo_pointery() - self.canvas.winfo_rooty())
        hit = [((b["x2"] - b["x1"]) * (b["y2"] - b["y1"]), i) for i, b in enumerate(self.boxes)
               if b["x1"] <= x <= b["x2"] and b["y1"] <= y <= b["y2"]]
        return min(hit)[1] if hit else -1

    def delete_box(self):
        i = self.target_box()
        if i >= 0:
            self.sel = i
            self.delete_selected()

    def start_chord(self):
        if self.target_box() < 0:
            self.set_msg("Pilih box atau arahkan kursor ke box dulu.")
            return
        self.chord = True
        self.set_msg("Ganti kelas: tekan index 0-9 (Esc batal)")

    def change_box_class(self, idx):
        i = self.target_box()
        if i < 0 or idx >= len(self.classes):
            self.set_msg("Index %d tidak ada." % idx)
            return
        self.sel = i
        self.set_class(idx)
        self.set_msg("Box diganti ke %d: %s" % (idx, self.classes[idx]))

    # -------------------------------------------------------- atur shortcut
    def shortcut_dialog(self):
        w = tk.Toplevel(self.root)
        w.title("Atur shortcut")
        w.transient(self.root)
        w.grab_set()
        keys = self.cfg.setdefault("keys", {})
        lb = tk.Listbox(w, width=70, height=len(ACTIONS), exportselection=False)
        lb.pack(padx=8, pady=8)
        info = tk.StringVar(value="Pilih aksi, klik Ubah, lalu tekan tombol baru.")
        ttk.Label(w, textvariable=info).pack()
        wait = [None]

        def get(a, d):
            return keys.get(a, d)

        def show(sel=0):
            lb.delete(0, "end")
            for a, label, d in ACTIONS:
                lb.insert("end", "%-42s %s" % (label, ", ".join(get(a, d)) or "-"))
            lb.selection_set(sel)

        def change():
            c = lb.curselection()
            if c:
                wait[0] = c[0]
                info.set("Tekan tombol baru... (Esc batal)")
                w.focus_set()

        def capture(e):
            if wait[0] is None:
                return
            key = key_name(e)
            kl = key.split("+")[-1]
            if kl in MODIFIER_KEYS:
                return "break"
            i, wait[0] = wait[0], None
            if kl == "escape" or key in "123456789" or key == "Ctrl+o":
                info.set("Dibatalkan (Esc, 1-9, dan Ctrl+O sudah dipakai).")
                return "break"
            # tombol yang sama dilepas dari aksi lain agar tidak bentrok
            for a, _, d in ACTIONS:
                if key in get(a, d):
                    keys[a] = [k for k in get(a, d) if k != key]
            keys[ACTIONS[i][0]] = [key]
            self.save_cfg()
            info.set("Tersimpan: %s" % key)
            show(i)
            return "break"

        def reset():
            keys.clear()
            self.save_cfg()
            show()

        row = ttk.Frame(w)
        row.pack(pady=8)
        ttk.Button(row, text="Ubah", command=change, takefocus=0).pack(side="left", padx=4)
        ttk.Button(row, text="Kembalikan bawaan", command=reset, takefocus=0).pack(side="left", padx=4)
        lb.config(font="TkFixedFont")
        lb.bind("<Double-Button-1>", lambda e: change())
        w.bind("<Key>", capture)
        lb.bind("<Key>", capture)
        show()

    # ----------------------------------------------------------- hapus gambar
    def delete_images(self):
        if self.busy or self.cur < 0:
            return
        sel = list(self.lb.curselection())
        full = [self.visible[i] for i in sel] if len(sel) > 1 else [self.cur]
        names = [self.files[i] for i in full]
        if len(names) > 1 and not messagebox.askyesno(
                "Hapus gambar", "Hapus %d gambar beserta labelnya?\n(Bisa dipulihkan: Ctrl+Shift+Z)" % len(names)):
            return
        self.save_current()
        trash = os.path.join(self.root_dir, "_trash", str(time.time_ns()))
        os.makedirs(os.path.join(trash, "labels"), exist_ok=True)
        batch, failed = [], 0
        for n in names:
            src = os.path.join(self.img_dir, n)
            try:
                shutil.move(src, os.path.join(trash, n))
            except OSError:
                failed += 1
                continue
            moves = [(os.path.join(trash, n), src)]
            lp = self.label_path(n)
            if os.path.exists(lp):
                dst = os.path.join(trash, "labels", os.path.basename(lp))
                # label dipakai bersama bila ada gambar lain bernama sama (a.jpg & a.png)
                stem = os.path.splitext(n)[0]
                shared = any(f != n and os.path.splitext(f)[0] == stem for f in self.files)
                (shutil.copy2 if shared else shutil.move)(lp, dst)
                moves.append((dst, lp))
            batch.append((n, self.state.pop(n, None), moves))
            self.files.remove(n)
        if batch:
            self.trash_stack.append((self.img_dir, batch))
        self._reload_list(self.pos)
        self.set_msg("%d gambar dihapus%s. Ctrl+Shift+Z untuk memulihkan." % (
            len(batch), ", %d gagal" % failed if failed else ""))

    def restore_images(self):
        if self.busy or not self.trash_stack or self.trash_stack[-1][0] != self.img_dir:
            return
        self.save_current()
        _, batch = self.trash_stack.pop()
        for n, st, moves in batch:
            for now, orig in moves:
                if not os.path.exists(orig):
                    shutil.move(now, orig)
            self.files.append(n)
            if st:
                self.state[n] = st
        self.files.sort(key=natural_key)
        self._reload_list(self.pos)
        self.set_msg("%d gambar dipulihkan." % len(batch))

    def _reload_list(self, pos):
        self.state_dirty = True
        self.cur = -1
        self.img = None
        self.dirty = False
        self.visible = self.compute_visible()
        self.fill_list()
        self.update_counts()
        self.show_pos(max(0, pos))
        self.save_state()

    # ------------------------------------------------------------ urutan kelas
    def class_order_dialog(self):
        if self.busy or not self.root_dir:
            messagebox.showinfo("Urutan kelas", "Buka folder gambar dulu.")
            return
        w = tk.Toplevel(self.root)
        w.title("Urutan kelas & preset")
        w.transient(self.root)
        w.grab_set()
        items = list(self.classes)
        ttk.Label(w, text="Posisi = ID kelas. Label yang sudah ada ikut disesuaikan.").pack(padx=8, pady=6)
        lb = tk.Listbox(w, width=40, height=10, exportselection=False)
        lb.pack(padx=8)

        def show(sel=0):
            lb.delete(0, "end")
            for i, n in enumerate(items):
                lb.insert("end", "%d: %s" % (i, n))
            lb.selection_set(sel)

        def move(d):
            c = lb.curselection()
            if c and 0 <= c[0] + d < len(items):
                i, j = c[0], c[0] + d
                items[i], items[j] = items[j], items[i]
                show(j)

        def rotate():
            items.append(items.pop(0))
            show()

        row = ttk.Frame(w)
        row.pack(pady=4)
        for text, cmd in (("Naik", lambda: move(-1)), ("Turun", lambda: move(1)), ("Rotate", rotate)):
            ttk.Button(row, text=text, command=cmd).pack(side="left", padx=2)

        presets = self.cfg.setdefault("presets", {})
        pv = tk.StringVar()
        pf = ttk.LabelFrame(w, text="Preset", padding=4)
        pf.pack(fill="x", padx=8, pady=4)
        cb = ttk.Combobox(pf, textvariable=pv, values=sorted(presets))
        cb.pack(fill="x")

        def use(e=None):
            p = presets.get(pv.get())
            if p:
                # kelas di luar preset ditaruh di akhir agar tidak ada label yang hilang
                have = {x.lower(): x for x in items}
                new = [have.get(x.lower(), x) for x in p]
                low = {x.lower() for x in new}
                items[:] = new + [x for x in items if x.lower() not in low]
                show()

        def save_preset():
            if pv.get().strip():
                presets[pv.get().strip()] = list(items)
                cb.config(values=sorted(presets))
                self.save_cfg()

        def del_preset():
            presets.pop(pv.get(), None)
            pv.set("")
            cb.config(values=sorted(presets))
            self.save_cfg()

        cb.bind("<<ComboboxSelected>>", use)
        ttk.Button(pf, text="Simpan preset (ketik nama di atas)", command=save_preset).pack(side="left", pady=4)
        ttk.Button(pf, text="Hapus preset", command=del_preset).pack(side="right", pady=4)

        def ok():
            try:
                self.apply_class_order(items)
            except OSError as ex:
                messagebox.showerror("Urutan kelas", "Gagal: %s\nCadangan label ada di folder _backup." % ex, parent=w)
                return
            w.destroy()
        ttk.Button(w, text="Terapkan", command=ok).pack(pady=8)
        show()

    def apply_class_order(self, new):
        self.save_current()
        mapping = {i: new.index(n) for i, n in enumerate(self.classes) if n in new}
        if any(k != v for k, v in mapping.items()):
            parts = self.lbl_dir.split(os.sep)
            top = self.lbl_dir
            if "labels" in parts:
                top = os.sep.join(parts[:len(parts) - parts[::-1].index("labels")])
            backup = os.path.join(self.root_dir, "_backup", "labels_%d" % time.time_ns())
            shutil.copytree(top, backup)
            for d, _, fs in os.walk(top):
                for f in fs:
                    if not f.endswith(".txt") or f == "classes.txt":
                        continue
                    p = os.path.join(d, f)
                    with open(p, "r", encoding="utf-8") as fh:
                        lines = fh.read().splitlines()
                    out = []
                    for line in lines:
                        t = line.split()
                        if t and t[0].isdigit():
                            t[0] = str(mapping.get(int(t[0]), int(t[0])))
                        out.append(" ".join(t))
                    with open(p, "w", encoding="utf-8") as fh:
                        fh.write("".join(x + "\n" for x in out))
        self.classes = list(new)
        self.classes_user = True
        self.cur_cls = 0
        self.save_classes()
        self.refresh_class_list()
        if self.cur >= 0:
            self.load_current()
        self.set_msg("Urutan kelas diterapkan.")

    # ------------------------------------------------------------ edit box
    def cycle_sel(self, step):
        if not self.boxes:
            return
        self.sel = (self.sel + step) % len(self.boxes) if self.sel >= 0 else (0 if step > 0 else len(self.boxes) - 1)
        self.refresh()

    def delete_selected(self):
        if 0 <= self.sel < len(self.boxes):
            self.push_undo()
            del self.boxes[self.sel]
            self.sel = -1
            self.mark_edit()
            self.refresh()

    def clear_boxes(self):
        if self.boxes:
            self.push_undo()
            self.boxes = []
            self.sel = -1
            self.mark_edit()
            self.refresh()

    def set_class(self, idx):
        if idx < 0 or idx >= len(self.classes):
            return
        self.cur_cls = idx
        self.sync_class_sel()
        if 0 <= self.sel < len(self.boxes) and self.boxes[self.sel]["cls"] != idx:
            self.push_undo()
            b = self.boxes[self.sel]
            b["cls"] = idx
            b["conf"] = None
            self.mark_edit()
            self.refresh()

    def on_class_select(self, e=None):
        sel = self.cls_lb.curselection()
        if sel and not self.busy:
            self.set_class(sel[0])
        self.canvas.focus_set()

    def on_box_select(self, e=None):
        sel = self.box_lb.curselection()
        if sel:
            self.sel = sel[0]
            self.redraw_overlay()
        self.canvas.focus_set()

    def copy_prev(self):
        if self.cur <= 0 or self.img is None:
            return
        iw, ih = self.img.size
        prev = read_label_file(self.label_path(self.files[self.cur - 1]), iw, ih)
        if not prev:
            self.set_msg("Gambar sebelumnya tidak punya box.")
            return
        self.push_undo()
        for b in prev:
            self.ensure_class(b["cls"])
        self.boxes.extend(prev)
        self.mark_edit()
        self.refresh()
        self.set_msg("%d box disalin dari gambar sebelumnya." % len(prev))

    def edit_classes(self):
        w = tk.Toplevel(self.root)
        w.title("Edit kelas")
        w.transient(self.root)
        w.grab_set()
        ttk.Label(w, text="Satu nama kelas per baris.\nURUTAN = ID kelas (baris 1 = ID 0). Jangan ubah urutan\nbila sudah ada label.").pack(padx=8, pady=6)
        t = tk.Text(w, width=40, height=12)
        t.pack(padx=8)
        t.insert("1.0", "\n".join(self.classes))

        def ok():
            names = [l.strip() for l in t.get("1.0", "end").splitlines() if l.strip()]
            if not names:
                return
            self.classes = names
            self.classes_user = True
            self.cur_cls = min(self.cur_cls, len(names) - 1)
            self.save_classes()
            self.refresh_class_list()
            self.refresh()
            w.destroy()
        ttk.Button(w, text="Simpan", command=ok).pack(pady=8)

    def show_manual(self, topic=0):
        w = getattr(self, "manual_win", None)
        if w is not None and w.winfo_exists():
            w.destroy()
        w = self.manual_win = tk.Toplevel(self.root)
        w.title("Buku panduan")
        w.geometry("900x600")
        left = ttk.Frame(w, padding=6)
        left.pack(side="left", fill="y")
        query = tk.StringVar()
        ttk.Label(left, text="Cari:").pack(anchor="w")
        ttk.Entry(left, textvariable=query).pack(fill="x")
        lb = tk.Listbox(left, width=22, exportselection=False, activestyle="none")
        lb.pack(fill="y", expand=True, pady=4)
        text = tk.Text(w, wrap="word", padx=14, pady=10, font="TkDefaultFont", spacing3=3)
        sb = ttk.Scrollbar(w, command=text.yview)
        text.config(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        text.pack(side="left", fill="both", expand=True)
        shown = []

        def show(e=None):
            sel = lb.curselection()
            if sel:
                title, body = MANUAL[shown[sel[0]]]
                text.config(state="normal")
                text.delete("1.0", "end")
                text.insert("1.0", title.upper() + "\n\n" + body)
                text.config(state="disabled")

        def fill(*_):
            q = query.get().lower()
            shown[:] = [i for i, (t, b) in enumerate(MANUAL) if q in (t + b).lower()]
            lb.delete(0, "end")
            for i in shown:
                lb.insert("end", MANUAL[i][0])
            if shown:
                lb.selection_set(shown.index(topic) if topic in shown and not q else 0)
                show()
        lb.bind("<<ListboxSelect>>", show)
        query.trace_add("write", fill)
        fill()
        # dialog lain memakai grab; ambil alih agar panduan tetap bisa diklik
        previous = w.grab_current()
        if previous is not None:
            w.grab_set()
            w.bind("<Destroy>", lambda e: e.widget is w and previous.winfo_exists() and previous.grab_set())

    def help_button(self, parent, title):
        topic = [t for t, _ in MANUAL].index(title)
        return ttk.Button(parent, text="? Panduan", command=lambda: self.show_manual(topic), takefocus=0)

    def open_setup(self):
        if not messagebox.askyesno("Pasang ulang library", "Aplikasi akan ditutup lalu launcher dibuka. Lanjut?"):
            return
        exe = os.environ["YOLO_LAUNCHER"]
        env = dict(os.environ, PYINSTALLER_RESET_ENVIRONMENT="1")
        self.on_close()
        try:
            self.root.winfo_exists()  # masih ada bila pengguna batal menutup
        except tk.TclError:
            subprocess.Popen([exe, "--setup"], env=env)

    def show_help(self):
        w = tk.Toplevel(self.root)
        w.title("Pintasan keyboard")
        t = tk.Text(w, width=78, height=38, wrap="word")
        t.pack(fill="both", expand=True, padx=6, pady=6)
        now = "".join("  %-40s %s\n" % (label, ", ".join(self.cfg.get("keys", {}).get(a, d)) or "-")
                      for a, label, d in ACTIONS)
        t.insert("1.0", "SHORTCUT AKTIF\n" + now + "\n" + HELP_TEXT)
        t.config(state="disabled")

    # ---------------------------------------------------------------- model
    def choose_model(self):
        p = filedialog.askopenfilename(title="Pilih bobot YOLOv8 (.pt)",
                                       filetypes=[("PyTorch", "*.pt"), ("Semua", "*.*")],
                                       initialdir=os.path.dirname(self.model_path) if self.model_path else None)
        if p:
            self.model_path = p
            self.model = None
            self.ensure_model()
            self.save_cfg()

    def adopt_model_names(self):
        try:
            names = self.model.names
            self.classes = [str(names[i]) for i in sorted(names)]
            self.save_classes()
        except Exception:
            pass

    def ensure_model(self):
        if self.model is not None:
            return True
        if not self.model_path or not os.path.exists(self.model_path):
            p = filedialog.askopenfilename(title="Pilih bobot YOLOv8 (.pt)",
                                           filetypes=[("PyTorch", "*.pt"), ("Semua", "*.*")])
            if not p:
                return False
            self.model_path = p
        try:
            from ultralytics import YOLO
        except ImportError:
            messagebox.showerror("Ultralytics belum terpasang", "Jalankan:  pip install ultralytics")
            return False
        self.set_msg("Memuat model...")
        self.root.config(cursor="watch")
        self.root.update_idletasks()
        try:
            self.model = load_model(self.model_path)
        except Exception as ex:
            self.root.config(cursor="")
            messagebox.showerror("Gagal memuat model", str(ex))
            return False
        self.root.config(cursor="")
        if not self.classes_user:
            self.adopt_model_names()
            self.refresh_class_list()
        else:
            try:
                if len(self.model.names) != len(self.classes):
                    messagebox.showwarning(
                        "Jumlah kelas berbeda",
                        "Model punya %d kelas, daftar kelas aplikasi %d.\nPastikan urutan ID sama (Edit > Edit kelas)."
                        % (len(self.model.names), len(self.classes)))
            except Exception:
                pass
        self.set_msg("Model dimuat: %s" % os.path.basename(self.model_path))
        self.save_cfg()
        return True

    def predict_paths(self, paths, conf, imgsz):
        """-> list of (boxes, (w, h)) dalam koordinat piksel gambar.
        conf/imgsz dibaca di thread utama (Tk tidak aman dipanggil dari thread lain)."""
        res = self.model.predict(paths, conf=conf, imgsz=imgsz, verbose=False)
        out = []
        ids = {n.lower(): i for i, n in enumerate(self.classes)}
        names = self.model.names
        for r in res:
            bl = []
            if r.boxes is not None and len(r.boxes):
                xyxy = r.boxes.xyxy.cpu().numpy()
                cl = r.boxes.cls.cpu().numpy()
                cf = r.boxes.conf.cpu().numpy()
                for (x1, y1, x2, y2), c, p in zip(xyxy, cl, cf):
                    bl.append({"cls": ids.get(str(names[int(c)]).lower(), int(c)), "x1": float(x1), "y1": float(y1),
                               "x2": float(x2), "y2": float(y2), "conf": float(p)})
            h, w = r.orig_shape[0], r.orig_shape[1]
            out.append((bl, (int(w), int(h))))
        return out

    def auto_current(self):
        if self.cur < 0 or self.busy or self.img is None:
            return
        if not self.ensure_model():
            return
        self.set_msg("Memproses...")
        self.root.update_idletasks()
        path = os.path.join(self.img_dir, self.files[self.cur])
        try:
            bl = self.predict_paths([path], float(self.conf_var.get()), self.get_imgsz())[0][0]
        except Exception as ex:
            messagebox.showerror("Gagal prediksi", str(ex))
            return
        for b in bl:
            self.ensure_class(b["cls"])
        self.push_undo()
        self.boxes = bl
        self.sel = -1
        self.dirty = True
        self.pending = "auto"
        self.refresh()
        self.set_msg("Auto-label: %d box (Ctrl+Z untuk membatalkan)" % len(bl))

    def batch_auto(self, mode):
        if self.busy or not self.files:
            return
        targets = []
        for name in self.files:
            st = self.state.get(name)
            s = st["s"] if st else "none"
            if s == mode:
                targets.append(name)
        if not targets:
            messagebox.showinfo("Auto-label", "Tidak ada gambar dengan status itu.")
            return
        what = "belum dilabel" if mode == "none" else "berstatus AUTO (belum direview)"
        if not messagebox.askyesno("Auto-label", "Auto-label %d gambar yang %s?\n\n"
                                   "Gambar yang sudah REVIEWED tidak akan disentuh." % (len(targets), what)):
            return
        if not self.ensure_model():
            return
        self.save_current()
        self.save_state()
        self.busy = True
        self.cancel = False
        self.batch_targets = set(targets)
        self.prog_val = 0
        self.prog.configure(maximum=len(targets), value=0)
        self.prog.grid()
        self.btn_cancel.grid()
        paths = [os.path.join(self.img_dir, n) for n in targets]
        conf, imgsz = float(self.conf_var.get()), self.get_imgsz()

        def worker():
            step = 16
            try:
                for i in range(0, len(targets), step):
                    if self.cancel:
                        break
                    res = self.predict_paths(paths[i:i + step], conf, imgsz)
                    self.q.put(("batch", targets[i:i + step], res))
            except Exception as ex:
                self.q.put(("err", "Auto-label gagal: %s" % ex))
            self.q.put(("bdone",))
        threading.Thread(target=worker, daemon=True).start()

    def cancel_job(self):
        if self.busy:
            self.cancel = True
            self.set_msg("Membatalkan...")

    def end_busy(self):
        self.busy = False
        self.prog.grid_remove()
        self.btn_cancel.grid_remove()
        self.save_state()
        self.update_counts()

    def rebuild_keep_current(self):
        cur = self.cur
        self.visible = self.compute_visible()
        self.fill_list()
        self.show_pos(self.vis_pos.get(cur, 0))

    # ------------------------------------------------------ poll antrean thread
    def poll(self):
        try:
            while True:
                self.handle_msg(self.q.get_nowait())
        except queue.Empty:
            pass
        self.root.after(80, self.poll)

    def handle_msg(self, m):
        t = m[0]
        if t == "batch":
            for name, (bl, (w, h)) in zip(m[1], m[2]):
                for b in bl:
                    self.ensure_class(b["cls"])
                write_label_file(self.label_path(name), bl, w, h)
                confs = [b["conf"] for b in bl]
                self.state[name] = {"s": "auto", "n": len(bl), "mc": min(confs) if confs else None}
            self.state_dirty = True
            self.prog_val += len(m[1])
            self.prog.configure(value=self.prog_val)
            self.set_msg("Auto-label %d / %d" % (self.prog_val, len(self.batch_targets)))
        elif t == "bdone":
            self.end_busy()
            self.set_msg("Auto-label selesai (%d gambar%s). Mulai review!" % (
                self.prog_val, ", dibatalkan" if self.cancel else ""))
            self.rebuild_keep_current()
        elif t == "err":
            messagebox.showerror("Error", m[1])
        elif t == "ext":
            _, vi, nv, i, nfr, saved = m
            frac = (vi + (min(i, nfr) / float(nfr) if nfr else 0)) / float(nv)
            self.prog.configure(maximum=100, value=frac * 100)
            self.set_msg("Ekstrak video %d/%d  frame %d  (tersimpan %d)" % (vi + 1, nv, i, saved))
        elif t == "extdone":
            out, saved = m[1], m[2]
            self.end_busy()
            self.set_msg("Selesai: %d frame disimpan ke %s" % (saved, out))
            if not saved:
                return
            if self.img_dir and os.path.normpath(out) == self.img_dir:
                self.save_current()
                self.open_folder(self.img_dir)
            elif messagebox.askyesno("Buka folder?", "%d frame tersimpan.\nBuka folder tujuan sekarang?" % saved):
                self.open_folder(out)
        elif t == "tlog":
            line = m[1]
            if line.startswith("BEST_PT="):
                self.train_best = line.split("=", 1)[1].strip()
            if self.tlog is not None and self.tw is not None and self.tw.winfo_exists():
                self.tlog.insert("end", line + "\n")
                if int(self.tlog.index("end-1c").split(".")[0]) > 3000:
                    self.tlog.delete("1.0", "500.0")
                self.tlog.see("end")
        elif t == "jlog":
            job = self.jobs.get(m[1])
            if job:
                line = m[2]
                if job["on_line"]:
                    try:
                        job["on_line"](line)
                    except Exception as ex:
                        line += "   [parse error: %s]" % ex
                if line.startswith("EVAL_JSON="):
                    line = "(hasil satu model diterima)"
                if job["win"].winfo_exists():
                    job["text"].insert("end", line + "\n")
                    job["text"].see("end")
        elif t == "jdone":
            job = self.jobs.get(m[1])
            if job:
                job["proc"] = None
                if job["win"].winfo_exists():
                    job["text"].insert("end", "\n=== selesai (kode %s) ===\n" % m[2])
                    job["text"].see("end")
                    job["stop"].config(state="disabled")
                if job["on_done"]:
                    job["on_done"](m[2])
        elif t == "tdone":
            if self.tlog is not None and self.tw is not None and self.tw.winfo_exists():
                self.tlog.insert("end", "\n=== Proses selesai (kode %s) ===\n" % m[1])
                if self.train_best:
                    self.tlog.insert("end", "Bobot terbaik: %s\n" % self.train_best)
                self.tlog.see("end")
                self.btn_usebest.config(state="normal" if self.train_best else "disabled")
                self.btn_start.config(state="normal")
                self.btn_stop.config(state="disabled")
            self.tproc = None

    # ----------------------------------------------------- ekstrak frame video
    def extract_frames(self):
        if self.busy:
            return
        try:
            import cv2  # noqa: F401
        except ImportError:
            messagebox.showerror("OpenCV belum terpasang", "Jalankan:  pip install opencv-python")
            return
        vids = filedialog.askopenfilenames(
            title="Pilih video (boleh banyak)",
            filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv *.m4v *.webm *.mpg"), ("Semua", "*.*")])
        if not vids:
            return
        every = simpledialog.askinteger("Ekstrak frame", "Ambil 1 frame setiap N frame\n(video 30 fps: 10 = 3 frame/detik):",
                                        initialvalue=10, minvalue=1, parent=self.root)
        if not every:
            return
        out = filedialog.askdirectory(title="Folder tujuan frame",
                                      initialdir=self.img_dir or os.path.dirname(vids[0]))
        if not out:
            return
        self.save_current()
        self.busy = True
        self.cancel = False
        self.prog.configure(maximum=100, value=0)
        self.prog.grid()
        self.btn_cancel.grid()

        def worker():
            import cv2
            saved = 0
            for vi, v in enumerate(vids):
                cap = cv2.VideoCapture(v)
                if not cap.isOpened():
                    continue
                nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                stem = os.path.splitext(os.path.basename(v))[0]
                i = 0
                while not self.cancel:
                    if not cap.grab():
                        break
                    if i % every == 0:
                        ok, fr = cap.retrieve()
                        if ok:
                            ok2, buf = cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 95])
                            if ok2:
                                buf.tofile(os.path.join(out, "%s_%06d.jpg" % (stem, i)))
                                saved += 1
                    i += 1
                    if i % 50 == 0:
                        self.q.put(("ext", vi, len(vids), i, nfr, saved))
                cap.release()
            self.q.put(("extdone", out, saved))
        threading.Thread(target=worker, daemon=True).start()

    # --------------------------------------------------------- ekspor dataset
    EXPORT_FORMATS = [
        ("yolo", "YOLO txt + data.yaml  ->  Ultralytics YOLOv5/v6/v7/v8/v9/v10/v11/v12 (+ data_legacy.yaml repo lama)"),
        ("darknet", "Darknet  ->  YOLOv3 / YOLOv4 (AlexeyAB): obj.names, obj.data, train.txt, valid.txt"),
        ("coco", "COCO JSON  ->  YOLOX, RT-DETR, MMYOLO, Detectron2 (category_id mulai 1)"),
        ("voc", "Pascal VOC XML  ->  TF Object Detection, Keras-YOLO, dll."),
    ]

    def export_dialog(self):
        if not self.files:
            messagebox.showinfo("Ekspor", "Buka folder gambar dulu.")
            return
        self.save_current()
        self.save_state()
        w = tk.Toplevel(self.root)
        w.title("Ekspor dataset")
        w.transient(self.root)
        w.grab_set()
        out = tk.StringVar(value=os.path.join(self.root_dir, "dataset_export"))
        val = tk.StringVar(value="20")
        only = tk.BooleanVar(value=True)
        smode = tk.StringVar(value=SPLIT_MODES[0][1])
        fm = {k: tk.BooleanVar(value=(k == "yolo")) for k, _ in self.EXPORT_FORMATS}
        f = ttk.Frame(w, padding=10)
        f.pack()
        ttk.Label(f, text="Folder keluaran:").grid(row=0, column=0, sticky="w")
        PathPicker(f, out, "dir", self, must_exist=False).grid(row=0, column=1, columnspan=2, sticky="we", padx=4, pady=2)
        ttk.Label(f, text="Persen validasi (target %):").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(f, textvariable=val, width=6).grid(row=1, column=1, sticky="w", padx=4)
        ttk.Checkbutton(f, text="Hanya gambar REVIEWED (sangat disarankan)", variable=only).grid(row=2, column=0, columnspan=3, sticky="w")
        ttk.Label(f, text="Metode split val:").grid(row=3, column=0, sticky="w", pady=2)
        ttk.Combobox(f, textvariable=smode, values=[x[1] for x in SPLIT_MODES], state="readonly",
                     width=60).grid(row=3, column=1, columnspan=2, sticky="w", padx=4)
        lf = ttk.LabelFrame(f, text="Format keluaran (tiap format masuk subfolder sendiri)")
        lf.grid(row=4, column=0, columnspan=3, sticky="we", pady=6)
        for k, label in self.EXPORT_FORMATS:
            ttk.Checkbutton(lf, text=label, variable=fm[k]).pack(anchor="w", padx=6, pady=1)
        ttk.Label(f, text="Gambar BARU (tanpa label) tidak pernah diekspor. Gambar ditautkan (hardlink) bila bisa, jadi hemat disk.",
                  foreground="#666").grid(row=5, column=0, columnspan=3, sticky="w", pady=4)

        def go():
            fmts = [k for k, _ in self.EXPORT_FORMATS if fm[k].get()]
            if not fmts:
                messagebox.showinfo("Ekspor", "Pilih minimal satu format.", parent=w)
                return
            try:
                frac = min(max(float(val.get()) / 100.0, 0.05), 0.5)
            except ValueError:
                frac = 0.2
            o = out.get().strip()
            if not o:
                return
            w.destroy()
            mode_key = [k for k, lab in SPLIT_MODES if lab == smode.get()][0]
            self.do_export(o, frac, only.get(), mode_key, fmts)
        ttk.Button(f, text="Ekspor", command=go).grid(row=6, column=1, pady=8)
        self.help_button(f, "Ekspor dataset").grid(row=6, column=2, sticky="e")

    def _tick(self, total):
        self._exp_i += 1
        if self._exp_i % 100 == 0:
            self.set_msg("Mengekspor %d/%d" % (self._exp_i, total))
            self.root.update_idletasks()

    def _label_text(self, name):
        try:
            with open(self.label_path(name), "r") as f:
                return f.read()
        except (IOError, OSError):
            return ""

    def _put_img_label(self, name, idir, ldir):
        put_file(os.path.join(self.img_dir, name), os.path.join(idir, name))
        if ldir:
            with open(os.path.join(ldir, os.path.splitext(name)[0] + ".txt"), "w") as f:
                f.write(self._label_text(name))

    def class_counts(self, name):
        cnt = {}
        try:
            with open(self.label_path(name), "r") as f:
                for line in f:
                    p = line.split()
                    if len(p) >= 5:
                        c = int(float(p[0]))
                        cnt[c] = cnt.get(c, 0) + 1
        except (IOError, OSError, ValueError):
            pass
        return cnt

    def split_balanced(self, items, frac, rng):
        """Pilih VIDEO untuk val agar tiap kelas punya porsi val (~frac) dan train tetap menyisakan
        >= 50% tiap kelas. Kelas yang tidak bisa dipisah per video (mis. hanya ada di satu video)
        diambil dari blok frame berurutan dengan jeda, supaya tetap bisa dievaluasi."""
        groups = {}
        for n in items:
            groups.setdefault(video_group(n), []).append(n)
        per_img = {n: self.class_counts(n) for n in items}
        vc = {}
        for g, names in groups.items():
            d = {}
            for n in names:
                for c, k in per_img[n].items():
                    d[c] = d.get(c, 0) + k
            vc[g] = d
        total = {}
        for d in vc.values():
            for c, k in d.items():
                total[c] = total.get(c, 0) + k
        target = {c: max(1, int(round(frac * k))) for c, k in total.items()}
        n_img_t = max(1, int(len(items) * frac))
        val_g, val_c, val_img = [], {}, 0
        remaining = sorted(groups)
        rng.shuffle(remaining)
        while remaining:
            if val_img >= n_img_t and all(val_c.get(c, 0) >= t for c, t in target.items()):
                break
            best, bsc = None, 0.0
            for g in remaining:
                if val_img + len(groups[g]) >= len(items):
                    continue
                if any(total[c] - val_c.get(c, 0) - k < 0.5 * total[c] for c, k in vc[g].items()):
                    continue
                gain = sum((min(val_c.get(c, 0) + k, target[c]) - min(val_c.get(c, 0), target[c])) / float(target[c])
                           for c, k in vc[g].items())
                sc = (gain + 0.01) / (len(groups[g]) / float(n_img_t) + 0.25)
                if sc > bsc:
                    best, bsc = g, sc
            if best is None:
                break
            remaining.remove(best)
            val_g.append(best)
            val_img += len(groups[best])
            for c, k in vc[best].items():
                val_c[c] = val_c.get(c, 0) + k
        val_set = set()
        for g in val_g:
            val_set.update(groups[g])
        drop, notes = set(), []
        for c in sorted(total):
            if val_c.get(c, 0) > 0:
                continue
            g = max(vc, key=lambda x: vc[x].get(c, 0))
            names = groups[g]
            pos = [i for i, n in enumerate(names) if per_img[n].get(c)]
            if not pos:
                continue
            m = max(1, int(len(names) * frac))
            end = pos[-1]
            start = max(0, end - m + 1)
            gap = max(2, int(len(names) * 0.03))
            block = names[start:end + 1]
            val_set.update(block)
            for n in block:
                for c2, k in per_img[n].items():
                    val_c[c2] = val_c.get(c2, 0) + k
            drop.update(names[max(0, start - gap):start])
            drop.update(names[end + 1:end + 1 + gap])
            notes.append("Kelas '%s' tidak bisa dipisah per video (hanya ada di video '%s'). %d frame berurutan "
                         "dipakai sebagai val, dengan jeda %d frame di kedua sisi yang tidak diekspor. "
                         "Frame berdekatan mirip, jadi angka val kelas ini cenderung terlalu optimistis; "
                         "tambah video baru untuk kelas ini." % (self.cname(c), g, len(block), gap))
        drop -= val_set
        return val_set, drop, notes

    def do_export(self, out, frac, only_rev, smode, formats):
        items = []
        for name in self.files:
            st = self.state.get(name)
            if not st or (only_rev and st["s"] != "rev"):
                continue
            items.append(name)
        if len(items) < 2:
            messagebox.showwarning("Ekspor", "Terlalu sedikit gambar yang memenuhi syarat (%d)." % len(items))
            return
        existing = [k for k in formats if os.path.exists(os.path.join(out, k))]
        if existing:
            if not messagebox.askyesno("Timpa?", "Subfolder berikut sudah ada dan akan DIHAPUS lalu dibuat ulang:\n%s\n\nLanjut?"
                                       % ", ".join(existing)):
                return
            for k in existing:
                shutil.rmtree(os.path.join(out, k))

        n_val = max(1, int(len(items) * frac))
        rng = random.Random(42)
        groups = {}
        for n in items:
            groups.setdefault(video_group(n), []).append(n)
        notes, drop = [], set()
        if smode in ("balanced", "video") and len(groups) < 2:
            val_set = set(items[-n_val:])      # satu video: blok kontigu di ujung
            mode = "blok akhir (hanya 1 video terdeteksi)"
        elif smode == "balanced":
            val_set, drop, notes = self.split_balanced(items, frac, rng)
            mode = "per video, seimbang per kelas (%d video)" % len(groups)
        elif smode == "video":
            keys = sorted(groups)
            rng.shuffle(keys)
            vs = []
            for k in keys:
                if vs and len(vs) >= n_val:
                    break
                if len(vs) + len(groups[k]) >= len(items):
                    continue
                vs.extend(groups[k])
            val_set = set(vs)
            mode = "per video, acak (%d video)" % len(groups)
        else:
            val_set = set(rng.sample(items, n_val))
            mode = "acak (RISIKO bocor antar frame mirip)"
        tr = [n for n in items if n not in val_set and n not in drop]
        va = [n for n in items if n in val_set]

        self.root.config(cursor="watch")
        self._exp_i = 0
        total = len(items) * len(formats)
        done = []
        try:
            for k in formats:
                getattr(self, "_exp_" + k)(os.path.join(out, k), tr, va, total)
                done.append(k)
        except Exception as ex:
            self.root.config(cursor="")
            messagebox.showerror("Ekspor gagal", "%s: %s" % (type(ex).__name__, ex))
            return
        self.root.config(cursor="")

        def tally(names):
            t = {}
            for n in names:
                for c, k in self.class_counts(n).items():
                    t[c] = t.get(c, 0) + k
            return t
        ct, cv = tally(tr), tally(va)
        lines, warns = [], []
        for c in sorted(set(ct) | set(cv)):
            lines.append("%s:  train %d  |  val %d" % (self.cname(c), ct.get(c, 0), cv.get(c, 0)))
            if ct.get(c, 0) and cv.get(c, 0) == 0:
                warns.append("Kelas '%s' TIDAK ada di val: tidak bisa dievaluasi." % self.cname(c))
            elif 0 < cv.get(c, 0) < 30:
                warns.append("Kelas '%s' hanya %d objek di val: angka kurang stabil." % (self.cname(c), cv[c]))
        warns += notes
        try:
            with open(os.path.join(out, "split_report.txt"), "w", encoding="utf-8") as f:
                f.write("Metode: %s\ntrain: %d gambar\nval: %d gambar\njeda (tidak diekspor): %d gambar\n\n"
                        % (mode, len(tr), len(va), len(drop)))
                f.write("Objek per kelas\n" + "\n".join("  " + l for l in lines) + "\n\nVideo (train / val / jeda)\n")
                trs, vas = set(tr), set(va)
                for g in sorted(groups):
                    f.write("  %s: %d / %d / %d\n" % (g, sum(1 for n in groups[g] if n in trs),
                                                     sum(1 for n in groups[g] if n in vas),
                                                     sum(1 for n in groups[g] if n in drop)))
                if warns:
                    f.write("\nCatatan\n" + "\n".join("  - " + w for w in warns) + "\n")
        except Exception:
            pass
        self.set_msg("Ekspor selesai.")
        msg = "train: %d gambar\nval: %d gambar%s\nsplit: %s\n\nObjek per kelas:\n%s\n\nFormat: %s\nFolder: %s" % (
            len(tr), len(va), ("\njeda: %d gambar (tidak diekspor)" % len(drop)) if drop else "",
            mode, "\n".join("  " + l for l in lines), ", ".join(done), out)
        if warns:
            messagebox.showwarning("Ekspor selesai (ada catatan)", msg + "\n\nCATATAN:\n- " + "\n- ".join(warns)
                                   + "\n\n(Laporan lengkap: split_report.txt)")
        else:
            messagebox.showinfo("Ekspor selesai", msg + "\n\n(Laporan lengkap: split_report.txt)")

    def _exp_yolo(self, base, tr, va, total):
        for sp, names in (("train", tr), ("val", va)):
            idir = os.path.join(base, "images", sp)
            ldir = os.path.join(base, "labels", sp)
            os.makedirs(idir)
            os.makedirs(ldir)
            for n in names:
                self._put_img_label(n, idir, ldir)
                self._tick(total)
        absb = os.path.abspath(base).replace("\\", "/")
        names_lines = ["  %d: %s" % (i, json.dumps(n)) for i, n in enumerate(self.classes)]
        yp = os.path.join(base, "data.yaml")
        with open(yp, "w", encoding="utf-8") as f:
            f.write("\n".join(["path: %s" % json.dumps(absb), "train: images/train", "val: images/val",
                               "nc: %d" % len(self.classes), "names:"] + names_lines) + "\n")
        # yaml gaya lama (YOLOv5/v6/v7 repo asli): path absolut, names berupa list
        with open(os.path.join(base, "data_legacy.yaml"), "w", encoding="utf-8") as f:
            f.write("train: %s\nval: %s\nnc: %d\nnames: %s\n" % (
                json.dumps(absb + "/images/train"), json.dumps(absb + "/images/val"),
                len(self.classes), json.dumps(self.classes)))
        self.last_yaml = yp

    def _exp_darknet(self, base, tr, va, total):
        data = os.path.join(base, "data")
        obj = os.path.join(data, "obj")
        os.makedirs(obj)
        os.makedirs(os.path.join(base, "backup"))
        for n in tr + va:
            self._put_img_label(n, obj, obj)       # darknet: label di samping gambar
            self._tick(total)
        with open(os.path.join(data, "train.txt"), "w") as f:
            f.write("".join("data/obj/%s\n" % n for n in tr))
        with open(os.path.join(data, "valid.txt"), "w") as f:
            f.write("".join("data/obj/%s\n" % n for n in va))
        with open(os.path.join(data, "obj.names"), "w", encoding="utf-8") as f:
            f.write("".join("%s\n" % n for n in self.classes))
        with open(os.path.join(data, "obj.data"), "w") as f:
            f.write("classes = %d\ntrain = data/train.txt\nvalid = data/valid.txt\n"
                    "names = data/obj.names\nbackup = backup/\n" % len(self.classes))

    def _exp_coco(self, base, tr, va, total):
        cats = [{"id": i + 1, "name": n, "supercategory": "none"} for i, n in enumerate(self.classes)]
        os.makedirs(os.path.join(base, "annotations"))
        for sp, names in (("train", tr), ("val", va)):
            idir = os.path.join(base, "images", sp)
            os.makedirs(idir)
            images, anns = [], []
            for n in names:
                w, h = image_size(os.path.join(self.img_dir, n))
                put_file(os.path.join(self.img_dir, n), os.path.join(idir, n))
                iid = len(images) + 1
                images.append({"id": iid, "file_name": n, "width": w, "height": h})
                for b in read_label_file(self.label_path(n), w, h):
                    bw, bh = b["x2"] - b["x1"], b["y2"] - b["y1"]
                    if bw <= 0 or bh <= 0:
                        continue
                    anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": b["cls"] + 1,
                                 "bbox": [round(b["x1"], 2), round(b["y1"], 2), round(bw, 2), round(bh, 2)],
                                 "area": round(bw * bh, 2), "iscrowd": 0})
                self._tick(total)
            with open(os.path.join(base, "annotations", "instances_%s.json" % sp), "w", encoding="utf-8") as f:
                json.dump({"info": {"description": "YOLO Auto-Labeler export"}, "images": images,
                           "annotations": anns, "categories": cats}, f)

    def _exp_voc(self, base, tr, va, total):
        jp = os.path.join(base, "JPEGImages")
        an = os.path.join(base, "Annotations")
        sets = os.path.join(base, "ImageSets", "Main")
        for d in (jp, an, sets):
            os.makedirs(d)
        for sp, names in (("train", tr), ("val", va)):
            with open(os.path.join(sets, sp + ".txt"), "w") as f:
                f.write("".join("%s\n" % os.path.splitext(n)[0] for n in names))
            for n in names:
                w, h = image_size(os.path.join(self.img_dir, n))
                put_file(os.path.join(self.img_dir, n), os.path.join(jp, n))
                objs = []
                for b in read_label_file(self.label_path(n), w, h):
                    x1, y1 = max(1, int(round(b["x1"]))), max(1, int(round(b["y1"])))
                    x2, y2 = min(w, int(round(b["x2"]))), min(h, int(round(b["y2"])))
                    if x2 <= x1 or y2 <= y1:
                        continue
                    objs.append("  <object>\n    <name>%s</name>\n    <pose>Unspecified</pose>\n"
                                "    <truncated>0</truncated>\n    <difficult>0</difficult>\n"
                                "    <bndbox><xmin>%d</xmin><ymin>%d</ymin><xmax>%d</xmax><ymax>%d</ymax></bndbox>\n"
                                "  </object>\n" % (xml_escape(self.cname(b["cls"])), x1, y1, x2, y2))
                xml = ("<annotation>\n  <folder>JPEGImages</folder>\n  <filename>%s</filename>\n"
                       "  <size><width>%d</width><height>%d</height><depth>3</depth></size>\n"
                       "  <segmented>0</segmented>\n%s</annotation>\n" % (xml_escape(n), w, h, "".join(objs)))
                with open(os.path.join(an, os.path.splitext(n)[0] + ".xml"), "w", encoding="utf-8") as f:
                    f.write(xml)
                self._tick(total)

    # ------------------------------------------------- job subprocess generik
    def run_job(self, title, script, args, on_line=None, on_done=None):
        self.job_seq += 1
        jid = self.job_seq
        win = tk.Toplevel(self.root)
        win.title(title)
        bar = ttk.Frame(win)
        bar.pack(fill="x", padx=8, pady=6)
        stop = ttk.Button(bar, text="Hentikan")
        stop.pack(side="left")
        ResourceMonitor(win, lambda: (self.jobs.get(jid) or {}).get("proc")).pack(fill="x", padx=8, pady=(0, 6))
        tf = ttk.Frame(win)
        tf.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        text = tk.Text(tf, width=110, height=24, bg="#111", fg="#ddd", font=("Courier", 9))
        sb = ttk.Scrollbar(tf, command=text.yview)
        text.config(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        text.pack(side="left", fill="both", expand=True)
        try:
            proc = subprocess.Popen(
                [sys.executable, "-u", script_file(script), json.dumps(args)],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                universal_newlines=True, bufsize=1, encoding="utf-8", errors="replace")
        except Exception as ex:
            messagebox.showerror(title, str(ex))
            win.destroy()
            return
        self.jobs[jid] = {"win": win, "text": text, "proc": proc, "stop": stop,
                          "on_line": on_line, "on_done": on_done}
        stop.config(command=lambda: self._job_stop(jid))
        win.protocol("WM_DELETE_WINDOW", lambda: self._job_close(jid))

        def reader():
            for line in proc.stdout:
                self.q.put(("jlog", jid, line.rstrip("\n")))
            proc.wait()
            self.q.put(("jdone", jid, proc.returncode))
        threading.Thread(target=reader, daemon=True).start()

    def _job_stop(self, jid):
        job = self.jobs.get(jid)
        if job and job["proc"] is not None:
            try:
                job["proc"].terminate()
            except Exception:
                pass

    def _job_close(self, jid):
        self._job_stop(jid)
        job = self.jobs.get(jid)
        if job:
            job["on_line"] = None
            job["on_done"] = None
            try:
                job["win"].destroy()
            except Exception:
                pass

    # ---------------------------------------------------------------- evaluasi
    def eval_dialog(self):
        w = tk.Toplevel(self.root)
        w.title("Evaluasi model")
        w.transient(self.root)
        w.grab_set()
        v = {
            "a": tk.StringVar(value=self.model_path),
            "b": tk.StringVar(value=self.train_best),
            "data": tk.StringVar(value=self.last_yaml or (os.path.join(self.root_dir, "dataset_export", "yolo", "data.yaml") if self.root_dir else "")),
            "imgsz": tk.StringVar(value=str(self.get_imgsz())),
            "conf": tk.StringVar(value="%.2f" % float(self.conf_var.get())),
            "device": tk.StringVar(value=""),
        }
        f = ttk.Frame(w, padding=10)
        f.pack()
        rows = [("Model A (lama / pembanding) .pt:", "a", True),
                ("Model B (baru, boleh kosong) .pt:", "b", True),
                ("data.yaml (pakai split val-nya):", "data", True),
                ("imgsz:", "imgsz", False),
                ("Confidence untuk hitung TP/FP/FN:", "conf", False),
                ("Device ('' otomatis, '0', 'cpu'):", "device", False)]
        for i, (lab, key, br) in enumerate(rows):
            ttk.Label(f, text=lab).grid(row=i, column=0, sticky="w", pady=2)
            if br:
                PathPicker(f, v[key], "yaml" if key == "data" else "model", self).grid(
                    row=i, column=1, columnspan=2, sticky="we", padx=4, pady=2)
            else:
                ttk.Entry(f, textvariable=v[key], width=12).grid(row=i, column=1, sticky="w", padx=4)
        ttk.Label(f, foreground="#666", justify="left",
                  text="Penting: gambar val tidak boleh dipakai melatih model A maupun B,\n"
                       "kalau tidak angkanya terlalu bagus (bocor). Gunakan val dari ekspor split per video.").grid(
            row=len(rows), column=0, columnspan=3, sticky="w", pady=6)

        def go():
            a = {k: v[k].get().strip() for k in v}
            if not os.path.exists(a["a"]) or not os.path.exists(a["data"]):
                messagebox.showerror("Evaluasi", "Model A atau data.yaml tidak ditemukan.", parent=w)
                return
            if a["b"] and not os.path.exists(a["b"]):
                messagebox.showerror("Evaluasi", "Model B tidak ditemukan.", parent=w)
                return
            try:
                args = {"models": [["A (lama)", a["a"]]] + ([["B (baru)", a["b"]]] if a["b"] else []),
                        "data": a["data"], "imgsz": int(a["imgsz"]), "conf": float(a["conf"]),
                        "device": a["device"]}
            except ValueError:
                messagebox.showerror("Evaluasi", "imgsz dan conf harus angka.", parent=w)
                return
            w.destroy()
            self.eval_data = []
            self.run_job("Evaluasi model", EVAL_SCRIPT, args, on_line=self._eval_line, on_done=self._eval_done)
        ttk.Button(f, text="Jalankan evaluasi", command=go).grid(row=len(rows) + 1, column=1, pady=8)
        self.help_button(f, "Evaluasi").grid(row=len(rows) + 1, column=2, sticky="e")

    def _eval_line(self, line):
        if line.startswith("EVAL_JSON="):
            self.eval_data.append(json.loads(line.split("=", 1)[1]))

    def _eval_done(self, rc):
        if not self.eval_data:
            messagebox.showerror("Evaluasi", "Tidak ada hasil (kode %s). Lihat log di jendela evaluasi." % rc)
            return
        self.show_eval_results()

    @staticmethod
    def _prf(m):
        tp, fp, fn = m["tp"], m["fp"], m["fn"]
        p = tp / float(tp + fp) if tp + fp else 0.0
        r = tp / float(tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        return p, r, f1

    def show_eval_results(self):
        data = self.eval_data
        two = len(data) == 2
        w = tk.Toplevel(self.root)
        w.title("Hasil evaluasi")
        cols = ("m", "a", "b", "d") if two else ("m", "a")
        tv = ttk.Treeview(w, columns=cols, show="headings", height=13)
        heads = {"m": "Metrik", "a": data[0]["label"], "b": data[1]["label"] if two else "", "d": "Selisih (B - A)"}
        for c in cols:
            tv.heading(c, text=heads[c])
            tv.column(c, width=230 if c == "m" else 140, anchor="w" if c == "m" else "e")
        tv.tag_configure("up", foreground="#1a8f3a")
        tv.tag_configure("down", foreground="#c0392b")
        tv.pack(fill="x", padx=8, pady=8)

        def val_of(d, key):
            m = d["metrics"]
            if key in ("p@", "r@", "f1@"):
                p, r, f1 = self._prf(m)
                return {"p@": p, "r@": r, "f1@": f1}[key]
            return m[key]
        spec = [("mAP50 (standar val)", "map50", "pct", 1), ("mAP50-95 (standar val)", "map", "pct", 1),
                ("Precision (standar val)", "p", "pct", 1), ("Recall (standar val)", "r", "pct", 1),
                ("Precision @ conf Anda", "p@", "pct", 1), ("Recall @ conf Anda", "r@", "pct", 1),
                ("F1 @ conf Anda", "f1@", "pct", 1),
                ("TP (deteksi benar)", "tp", "int", 1), ("FP (box salah/berlebih)", "fp", "int", -1),
                ("FN (flare terlewat)", "fn", "int", -1), ("Jumlah gambar val", "n_img", "int", 0)]
        for name, key, kind, good in spec:
            vals = [val_of(d, key) for d in data]
            fmt = (lambda x: "%.1f%%" % (x * 100)) if kind == "pct" else (lambda x: "%d" % x)
            row = [name] + [fmt(x) for x in vals]
            tag = ()
            if two:
                dv = vals[1] - vals[0]
                row.append(("%+.1f poin" % (dv * 100)) if kind == "pct" else ("%+d" % dv))
                if good and abs(dv) > 1e-9:
                    tag = ("up",) if dv * good > 0 else ("down",)
            tv.insert("", "end", values=row, tags=tag)

        notes = []
        if two:
            ma, mb = data[0]["metrics"], data[1]["metrics"]
            d_map = mb["map"] - ma["map"]
            d_fn = mb["fn"] - ma["fn"]
            if d_map > 0.005 and d_fn <= max(1, ma["fn"] * 0.05):
                notes.append("Heuristik: Model B tampak lebih baik (mAP50-95 naik, flare terlewat tidak bertambah).")
            elif d_map > 0.005:
                notes.append("Heuristik: mAP naik tetapi flare terlewat (FN) bertambah. Periksa gambar bermasalah sebelum mengganti model.")
            elif d_map < -0.005:
                notes.append("Heuristik: Model B lebih buruk dari A pada val ini. Cek kualitas label atau kebocoran data.")
            else:
                notes.append("Heuristik: selisih mAP kecil. Bandingkan juga gambar bermasalah, jangan hanya angka.")
        n_img = data[-1]["metrics"]["n_img"]
        if n_img < 100:
            notes.append("Val hanya %d gambar: angka kurang stabil, jangan terlalu percaya selisih kecil." % n_img)
        notes.append("TP/FP/FN dihitung dengan IoU >= 0.5 pada conf yang Anda isi; 'standar val' adalah metrik resmi Ultralytics.")
        ttk.Label(w, text="\n".join(notes), wraplength=700, justify="left").pack(anchor="w", padx=8)
        bf = ttk.Frame(w)
        bf.pack(fill="x", padx=8, pady=8)
        ttk.Button(bf, text="Tampilkan gambar bermasalah (model %s) di daftar" % data[-1]["label"],
                   command=lambda: self.use_failures(data[-1])).pack(side="left")

    def use_failures(self, d):
        fails = d.get("fails", {})
        self.fail_info = {k: list(v) for k, v in fails.items()}
        if self.root_dir:
            try:
                with open(os.path.join(self.root_dir, "eval_failures.csv"), "w", encoding="utf-8") as f:
                    f.write("file,tp,fp,fn\n")
                    for k in sorted(fails, key=lambda n: -(fails[n][1] + fails[n][2])):
                        f.write("%s,%d,%d,%d\n" % (k, fails[k][0], fails[k][1], fails[k][2]))
            except Exception:
                pass
        if not self.files:
            messagebox.showinfo("Gambar bermasalah", "Buka folder gambar asli dulu, lalu klik tombol ini lagi.")
            return
        present = [n for n in self.fail_info if n in set(self.files)]
        if not present:
            messagebox.showinfo("Gambar bermasalah", "%d gambar bermasalah, tapi tidak ada di folder yang sedang dibuka." % len(self.fail_info))
            return
        self.filter_var.set("Bermasalah (hasil evaluasi)")
        self.on_filter()
        self.set_msg("%d gambar bermasalah (terparah di atas). Koreksi label di sini, lalu ekspor ulang." % len(present))

    # ------------------------------------------------------------ tes video
    def video_test_dialog(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            messagebox.showerror("OpenCV belum terpasang", "Jalankan:  pip install opencv-python")
            return
        if self.vt is not None and self.vt.win.winfo_exists():
            self.vt.win.lift()
            return
        self.vt = VideoTestWindow(self)

    # ------------------------------------------------------------ export model
    def export_model_dialog(self):
        w = tk.Toplevel(self.root)
        w.title("Export model")
        w.transient(self.root)
        w.grab_set()
        v = {"model": tk.StringVar(value=self.model_path),
             "format": tk.StringVar(value=MODEL_FORMATS[0][1]),
             "imgsz": tk.StringVar(value=str(self.get_imgsz())),
             "device": tk.StringVar(value=""),
             "data": tk.StringVar(value=self.last_yaml)}
        half = tk.BooleanVar(value=False)
        dyn = tk.BooleanVar(value=False)
        simp = tk.BooleanVar(value=True)
        int8 = tk.BooleanVar(value=False)
        f = ttk.Frame(w, padding=10)
        f.pack()
        ttk.Label(f, text="Model (.pt):").grid(row=0, column=0, sticky="w", pady=2)
        PathPicker(f, v["model"], "model", self).grid(row=0, column=1, columnspan=2, sticky="we", padx=4, pady=2)
        ttk.Label(f, text="Format:").grid(row=1, column=0, sticky="w", pady=2)
        ttk.Combobox(f, textvariable=v["format"], values=[x[1] for x in MODEL_FORMATS],
                     state="readonly", width=70).grid(row=1, column=1, columnspan=2, sticky="w", padx=4)
        ttk.Label(f, text="imgsz:").grid(row=2, column=0, sticky="w", pady=2)
        ttk.Entry(f, textvariable=v["imgsz"], width=8).grid(row=2, column=1, sticky="w", padx=4)
        ttk.Label(f, text="Device ('' otomatis, '0' GPU):").grid(row=3, column=0, sticky="w", pady=2)
        ttk.Entry(f, textvariable=v["device"], width=8).grid(row=3, column=1, sticky="w", padx=4)
        ttk.Checkbutton(f, text="FP16 (half) - butuh GPU; disarankan untuk TensorRT/Jetson", variable=half).grid(row=4, column=1, columnspan=2, sticky="w")
        ttk.Checkbutton(f, text="ONNX: dynamic axes", variable=dyn).grid(row=5, column=1, columnspan=2, sticky="w")
        ttk.Checkbutton(f, text="ONNX: simplify", variable=simp).grid(row=6, column=1, columnspan=2, sticky="w")
        ttk.Checkbutton(f, text="INT8 (TFLite/TensorRT/OpenVINO) - butuh data.yaml untuk kalibrasi", variable=int8).grid(row=7, column=1, columnspan=2, sticky="w")
        ttk.Label(f, text="data.yaml (kalibrasi INT8):").grid(row=8, column=0, sticky="w", pady=2)
        PathPicker(f, v["data"], "yaml", self).grid(row=8, column=1, columnspan=2, sticky="we", padx=4, pady=2)
        ttk.Label(f, foreground="#666", justify="left",
                  text="TensorRT (.engine) harus dibangun di perangkat tujuannya (misal Jetson), bukan di PC lain.\n"
                       "Untuk ONNX, paket onnx/onnxruntime/onnxslim dipasang otomatis bila belum ada.\n"
                       "Python yang dipakai: %s  (bila pemasangan gagal, coba Python 3.11/3.12)." % sys.version.split()[0]).grid(
            row=9, column=0, columnspan=3, sticky="w", pady=6)

        def go():
            fmt = [k for k, lab in MODEL_FORMATS if lab == v["format"].get()]
            if not fmt or not os.path.exists(v["model"].get()):
                messagebox.showerror("Export", "Model atau format tidak valid.", parent=w)
                return
            try:
                args = {"model": v["model"].get().strip(), "format": fmt[0], "imgsz": int(v["imgsz"].get()),
                        "half": half.get(), "dynamic": dyn.get(), "simplify": simp.get(),
                        "int8": int8.get(), "data": v["data"].get().strip(), "device": v["device"].get().strip()}
            except ValueError:
                messagebox.showerror("Export", "imgsz harus angka.", parent=w)
                return
            w.destroy()
            self.export_path = ""
            self.run_job("Export model", EXPORT_SCRIPT, args,
                         on_line=self._export_line, on_done=self._export_done)
        ttk.Button(f, text="Export", command=go).grid(row=10, column=1, pady=8)
        self.help_button(f, "Export model").grid(row=10, column=2, sticky="e")

    def _export_line(self, line):
        if line.startswith("EXPORT_PATH="):
            self.export_path = line.split("=", 1)[1].strip()

    def _export_done(self, rc):
        if self.export_path:
            messagebox.showinfo("Export selesai", "Hasil export:\n%s" % self.export_path)
        else:
            messagebox.showerror("Export", "Export gagal (kode %s).\n\nLihat log di jendela export. Bila ada pesan "
                                 "PIP_FAILED, pasang paket secara manual atau pakai Python 3.11/3.12." % rc)

    # --------------------------------------------------------------- training
    def train_dialog(self):
        if self.tw is not None and self.tw.winfo_exists():
            self.tw.lift()
            return
        w = tk.Toplevel(self.root)
        self.tw = w
        w.title("Training YOLOv8")
        f = ttk.Frame(w, padding=8)
        f.pack(fill="x")
        v = {
            "model": tk.StringVar(value=self.model_path),
            "data": tk.StringVar(value=self.last_yaml or (os.path.join(self.root_dir, "dataset_export", "yolo", "data.yaml") if self.root_dir else "")),
            "epochs": tk.StringVar(value="50"),
            "imgsz": tk.StringVar(value=str(self.get_imgsz())),
            "batch": tk.StringVar(value="16"),
            "lr0": tk.StringVar(value="0.0005"),
            "optimizer": tk.StringVar(value="AdamW"),
            "freeze": tk.StringVar(value="0"),
            "device": tk.StringVar(value=""),
            "project": tk.StringVar(value=os.path.join(self.root_dir or os.path.expanduser("~"), "runs")),
            "name": tk.StringVar(value="flare_v2"),
            "workers": tk.StringVar(value="2"),
            "patience": tk.StringVar(value="30"),
        }
        rows = [("Model dasar (.pt) - fine-tune dari sini:", "model", True),
                ("data.yaml:", "data", True),
                ("Epochs:", "epochs", False), ("imgsz:", "imgsz", False),
                ("Batch (kecil bila VRAM/RAM terbatas; -1 = otomatis di GPU):", "batch", False),
                ("lr0 (hanya berlaku bila optimizer bukan auto):", "lr0", False),
                ("Optimizer (auto = lr0 DIABAIKAN):", "optimizer", False),
                ("Freeze layer (0 = tidak, 10 = bekukan backbone):", "freeze", False),
                ("Device ('' otomatis, '0' GPU, 'cpu'):", "device", False),
                ("Folder project:", "project", False), ("Nama run:", "name", False),
                ("Workers (0-2 aman di Windows; kecil = hemat RAM):", "workers", False),
                ("Patience (stop bila tak membaik N epoch):", "patience", False)]
        for i, (lab, key, browse) in enumerate(rows):
            label = ttk.Label(f, text=lab)
            label.grid(row=i, column=0, sticky="w", pady=1)
            Tip(label, lambda t=TRAIN_TIPS[key]: t)
            if browse:
                PathPicker(f, v[key], "yaml" if key == "data" else "model", self).grid(
                    row=i, column=1, columnspan=2, sticky="we", padx=4, pady=2)
            elif key == "optimizer":
                ttk.Combobox(f, textvariable=v[key], values=["auto", "AdamW", "SGD", "Adam"],
                             state="readonly", width=12).grid(row=i, column=1, sticky="w", padx=4)
            else:
                ttk.Entry(f, textvariable=v[key], width=20).grid(row=i, column=1, sticky="w", padx=4)
        pf = ttk.Frame(w, padding=(8, 4))
        pf.pack(fill="x")
        ttk.Label(pf, text="Pilihan cepat:").pack(side="left")

        def preset(values):
            for key, val in zip(("epochs", "batch", "patience", "optimizer", "lr0", "freeze"), values):
                v[key].set(val)
        for name, values in TRAIN_PRESETS.items():
            ttk.Button(pf, text=name, command=lambda x=values: preset(x)).pack(side="left", padx=3)
        self.help_button(pf, "Training").pack(side="right")
        vf = ttk.Frame(w, padding=(8, 0))
        vf.pack(fill="x")
        ver = tk.StringVar()
        size = tk.StringVar(value="s (kecil)")
        sizes = ["n (nano)", "s (kecil)", "m (sedang)", "l (besar)", "x (ekstra)"]

        def pick(e=None):
            if ver.get():
                pat, letters = YOLO_VERSIONS[ver.get()]
                v["model"].set(pat % letters[sizes.index(size.get())])
        ttk.Label(vf, text="Atau mulai dari versi YOLO:").pack(side="left")
        for var, vals in ((ver, list(YOLO_VERSIONS)), (size, sizes)):
            c = ttk.Combobox(vf, textvariable=var, values=vals, state="readonly", width=20)
            c.pack(side="left", padx=4, pady=4)
            c.bind("<<ComboboxSelected>>", pick)
        bf = ttk.Frame(w, padding=(8, 0))
        bf.pack(fill="x")
        self.btn_start = ttk.Button(bf, text="Mulai training", command=lambda: self.start_train(v))
        self.btn_start.pack(side="left", padx=2)
        self.btn_stop = ttk.Button(bf, text="Hentikan", state="disabled", command=self.stop_train)
        self.btn_stop.pack(side="left", padx=2)
        self.btn_usebest = ttk.Button(bf, text="Pakai bobot terbaik untuk auto-label", state="disabled",
                                      command=self.use_best)
        self.btn_usebest.pack(side="left", padx=2)
        self.mon = ResourceMonitor(w, lambda: self.tproc)
        self.mon.pack(fill="x", padx=8, pady=(8, 0))
        tf = ttk.Frame(w)
        tf.pack(fill="both", expand=True, padx=8, pady=8)
        self.tlog = tk.Text(tf, width=110, height=22, bg="#111", fg="#ddd", font=("Courier", 9))
        sb = ttk.Scrollbar(tf, command=self.tlog.yview)
        self.tlog.config(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.tlog.pack(side="left", fill="both", expand=True)

    def start_train(self, v):
        if self.tproc is not None:
            return
        a = {k: v[k].get().strip() for k in v}
        official = a["model"] in [p % c for p, ls in YOLO_VERSIONS.values() for c in ls]
        if not (official or os.path.exists(a["model"])) or not os.path.exists(a["data"]):
            messagebox.showerror("Training", "File model atau data.yaml tidak ditemukan.")
            return
        try:
            args = {"model": a["model"], "data": a["data"], "epochs": int(a["epochs"]),
                    "imgsz": int(a["imgsz"]), "batch": int(a["batch"]), "lr0": float(a["lr0"]),
                    "device": a["device"], "project": a["project"], "name": a["name"],
                    "workers": int(a["workers"]), "patience": int(a["patience"]),
                    "optimizer": a["optimizer"], "freeze": int(a["freeze"])}
        except ValueError:
            messagebox.showerror("Training", "Epochs/imgsz/batch/lr0/workers/patience/freeze harus angka.")
            return
        self.train_best = ""
        self.tlog.delete("1.0", "end")
        self.tlog.insert("end", "Memulai training...\n")
        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.btn_usebest.config(state="disabled")
        try:
            script, env = TRAIN_SCRIPT, dict(os.environ)
            if is_v5_legacy(args["model"]):
                self.tlog.insert("end", "Model YOLOv5 asli: memakai train.py YOLOv5 v7.0\n")
                script = V5_TRAIN_SCRIPT
                env.update(V5_REPO=v5_repo(), TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1",
                           YOLOv5_AUTOINSTALL="false", WANDB_MODE="disabled")
                for k in ("data", "project", "model"):
                    args[k] = os.path.abspath(args[k])
            self.tproc = subprocess.Popen(
                [sys.executable, "-u", script_file(script), json.dumps(args)], env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                universal_newlines=True, bufsize=1, encoding="utf-8", errors="replace")
        except Exception as ex:
            messagebox.showerror("Training", str(ex))
            self.btn_start.config(state="normal")
            self.tproc = None
            return
        proc = self.tproc

        def reader():
            for line in proc.stdout:
                self.q.put(("tlog", line.rstrip("\n")))
            proc.wait()
            self.q.put(("tdone", proc.returncode))
        threading.Thread(target=reader, daemon=True).start()

    def stop_train(self):
        if self.tproc is not None:
            try:
                self.tproc.terminate()
            except Exception:
                pass

    def use_best(self):
        if self.train_best and os.path.exists(self.train_best):
            self.model_path = self.train_best
            self.model = None
            self.save_cfg()
            self.set_msg("Model auto-label diganti: %s (dimuat saat dipakai)" % self.train_best)
            messagebox.showinfo("Model diganti", "Auto-label berikutnya memakai:\n%s" % self.train_best)

    # ------------------------------------------------------------------ tutup
    def on_close(self):
        if self.busy:
            if not messagebox.askyesno("Proses berjalan", "Proses masih berjalan. Tetap keluar?"):
                return
            self.cancel = True
        try:
            self.save_current()
            self.save_state()
            self.save_cfg()
        except Exception:
            pass
        if self.tproc is not None:
            try:
                self.tproc.terminate()
            except Exception:
                pass
        for jid in list(self.jobs):
            self._job_stop(jid)
        if self.vt is not None:
            self.vt.stop = True
            self.vt.closed = True
        self.root.destroy()


def main():
    root = tk.Tk()
    app = App(root)
    start = None
    if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]):
        start = sys.argv[1]
    if start:
        root.after(200, lambda: app.open_folder(start))
    if TORCH_ERR:
        root.after(400, lambda: messagebox.showwarning(
            "PyTorch gagal dimuat",
            "%s\n\nAuto-label, tes video, dan evaluasi butuh PyTorch.\n"
            "1) Pasang Microsoft Visual C++ Redistributable x64 (2015-2022):\n"
            "   https://aka.ms/vs/17/release/vc_redist.x64.exe\n"
            "2) Coba di terminal (venv aktif):  python -c \"import torch\"\n"
            "3) Bila masih gagal, pakai venv Python 3.12 dan pasang ulang torch." % TORCH_ERR))
    root.mainloop()


if __name__ == "__main__":
    main()