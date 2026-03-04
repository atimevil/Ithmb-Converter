"""
iPod Photo Database (.ithmb) Full Converter
Converts iPod Classic ithmb files to JPEG/PNG images with GUI
+ Real-ESRGAN x4 upscaling via ONNX Runtime (Intel Arc DirectML)
"""

import os
import struct
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import io

# ─────────────────────────────────────────────
# Upscaler (Real-ESRGAN x4, ONNX + DirectML)
# ─────────────────────────────────────────────

ONNX_PATH = os.path.join(os.path.dirname(__file__), "models", "RealESRGAN_x4plus.onnx")
_upscale_session = None


def get_upscale_session():
    """ONNX 세션 싱글턴 (첫 호출 시 로드)."""
    global _upscale_session
    if _upscale_session is None:
        import onnxruntime as ort
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        _upscale_session = ort.InferenceSession(ONNX_PATH, providers=providers)
    return _upscale_session


def upscale_image(img: Image.Image) -> Image.Image:
    """Real-ESRGAN x4 업스케일."""
    import numpy as np
    sess = get_upscale_session()
    arr = np.array(img.convert("RGB")).astype(np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)[np.newaxis]            # 1CHW
    out = sess.run(["output"], {"input": arr})[0]       # 1CHW
    out = np.clip(out[0].transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(out)

# ─────────────────────────────────────────────
# Photo Database Parser
# ─────────────────────────────────────────────

KNOWN_TYPES = {
    1015: {"desc": "Thumbnail (130×88)",   "ext": "F1015"},
    1019: {"desc": "TV-Out / Large (720×480)", "ext": "F1019"},
    1024: {"desc": "Screen (320×240)",     "ext": "F1024"},
    1036: {"desc": "Mini Thumb (50×41)",   "ext": "F1036"},
}


def parse_photo_database(db_path: str) -> dict:
    """Parse Photo Database and return image metadata per file type."""
    with open(db_path, "rb") as f:
        data = f.read()

    images_by_type = {}   # corr_id -> list of {offset, size, width, height, file_idx}
    img_index = {}        # corr_id -> global image counter

    pos = 0
    while pos < len(data) - 4:
        sig = data[pos:pos+4]

        if sig == b'mhni':
            if pos + 76 > len(data):
                pos += 1
                continue
            hdr = data[pos:pos+76]
            corr_id   = struct.unpack_from('<I', hdr, 16)[0]
            raw_off   = struct.unpack_from('<I', hdr, 20)[0]   # byte offset in ithmb
            img_size  = struct.unpack_from('<I', hdr, 24)[0]
            height    = struct.unpack_from('<H', hdr, 32)[0]
            width     = img_size // (2 * height) if height > 0 else 0

            if corr_id in KNOWN_TYPES and img_size > 0:
                if corr_id not in images_by_type:
                    images_by_type[corr_id] = []
                images_by_type[corr_id].append({
                    "offset": raw_off,
                    "size":   img_size,
                    "width":  width,
                    "height": height,
                })

            total_len = struct.unpack_from('<I', hdr, 8)[0]
            pos += max(total_len, 76)
        else:
            pos += 1

    return images_by_type


def find_ithmb_files(thumbs_dir: str, corr_id: int) -> list:
    """Return sorted list of ithmb file paths for a given correlation ID."""
    prefix = f"F{corr_id}_"
    files = []
    try:
        for name in os.listdir(thumbs_dir):
            if name.upper().startswith(prefix.upper()) and name.lower().endswith(".ithmb"):
                files.append(os.path.join(thumbs_dir, name))
    except FileNotFoundError:
        pass
    return sorted(files)


def read_image_bytes(ithmb_files: list, byte_offset: int, size: int) -> bytes | None:
    """Read raw pixel bytes from possibly multi-part ithmb file set."""
    cumulative = 0
    for path in ithmb_files:
        file_size = os.path.getsize(path)
        if byte_offset < cumulative + file_size:
            local_offset = byte_offset - cumulative
            with open(path, "rb") as f:
                f.seek(local_offset)
                raw = f.read(size)
            return raw if len(raw) == size else None
        cumulative += file_size
    return None


def decode_rgb565(raw: bytes, width: int, height: int, big_endian: bool = False) -> Image.Image:
    """Decode raw RGB565 bytes to PIL Image.
    iPod Classic uses little-endian RGB565 (big_endian=False by default)."""
    fmt = ">H" if big_endian else "<H"
    pixels = bytearray(width * height * 3)
    idx = 0
    for i in range(0, min(len(raw) - 1, width * height * 2), 2):
        val = struct.unpack_from(fmt, raw, i)[0]
        r = ((val >> 11) & 0x1F) * 255 // 31
        g = ((val >>  5) & 0x3F) * 255 // 63
        b = ((val      ) & 0x1F) * 255 // 31
        pixels[idx]     = r
        pixels[idx + 1] = g
        pixels[idx + 2] = b
        idx += 3
    return Image.frombytes("RGB", (width, height), bytes(pixels))


# ─────────────────────────────────────────────
# GUI Application
# ─────────────────────────────────────────────

THUMB_SIZE = (130, 88)
PREVIEW_COLS = 5
BG = "#1e1e2e"
BG2 = "#2a2a3e"
FG = "#cdd6f4"
ACCENT = "#89b4fa"
GREEN = "#a6e3a1"
RED = "#f38ba8"
YELLOW = "#f9e2af"


class IthmConverter(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("iPod ithmb Converter  —  Full Version")
        self.geometry("1020x780")
        self.minsize(800, 600)
        self.configure(bg=BG)

        self._photos_dir = tk.StringVar()
        self._output_dir = tk.StringVar()
        self._format_var = tk.StringVar(value="JPEG")
        self._quality_var = tk.IntVar(value=90)
        self._type_var = tk.StringVar(value="1024")  # default: screen size
        self._status_var = tk.StringVar(value="폴더를 선택하세요.")
        self._progress_var = tk.DoubleVar(value=0.0)
        self._preview_var = tk.StringVar(value="1024")

        self._images_meta: dict = {}
        self._thumbs_dir: str = ""
        self._tk_images: list = []   # keep references
        self._converting = False

        # 업스케일 관련
        self._up_input_dir  = tk.StringVar()
        self._up_output_dir = tk.StringVar()
        self._up_quality    = tk.IntVar(value=95)
        self._upscaling     = False

        self._build_ui()

    # ── UI Construction ──────────────────────

    def _build_ui(self):
        # ── Header ──
        hdr = tk.Frame(self, bg=ACCENT, pady=8)
        hdr.pack(fill="x")
        tk.Label(hdr, text="🎵 iPod ithmb Converter", font=("Segoe UI", 16, "bold"),
                 bg=ACCENT, fg=BG).pack()
        tk.Label(hdr, text="iPod Classic Photo Database → JPEG / PNG  |  Real-ESRGAN x4 Upscaler",
                 font=("Segoe UI", 9), bg=ACCENT, fg=BG).pack()

        # ── 탭 ──
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=10, pady=6)

        # 탭 1: 변환
        tab_convert = tk.Frame(nb, bg=BG)
        nb.add(tab_convert, text="  변환  ")
        self._build_convert_tab(tab_convert)

        # 탭 2: 업스케일
        tab_upscale = tk.Frame(nb, bg=BG)
        nb.add(tab_upscale, text="  AI 업스케일 (x4)  ")
        self._build_upscale_tab(tab_upscale)

        # Bottom status bar
        self._build_status()

    def _build_convert_tab(self, parent):
        content = tk.Frame(parent, bg=BG)
        content.pack(fill="both", expand=True, padx=6, pady=6)

        left = tk.Frame(content, bg=BG2, bd=0, relief="flat", width=280)
        left.pack(side="left", fill="y", padx=(0, 10))
        left.pack_propagate(False)
        self._build_controls(left)

        right = tk.Frame(content, bg=BG)
        right.pack(side="left", fill="both", expand=True)
        self._build_preview(right)

    def _build_upscale_tab(self, parent):
        content = tk.Frame(parent, bg=BG)
        content.pack(fill="both", expand=True, padx=16, pady=16)

        # ── 왼쪽: 설정 패널 ──
        left = tk.Frame(content, bg=BG2, width=300)
        left.pack(side="left", fill="y", padx=(0,14))
        left.pack_propagate(False)

        tk.Label(left, text="", bg=BG2).pack()

        # 입력 폴더
        sf = self._section(left, "📂 입력 폴더 (변환된 사진)")
        self._folder_entry(sf, "입력:", self._up_input_dir, self._browse_up_input)

        # 출력 폴더
        of = self._section(left, "💾 출력 폴더")
        self._folder_entry(of, "출력:", self._up_output_dir, self._browse_up_output)

        # 품질
        qf = self._section(left, "🎚  JPEG 품질")
        qrow = tk.Frame(qf, bg=BG2)
        qrow.pack(fill="x", padx=10)
        self._up_q_label = tk.Label(qrow, text="95", bg=BG2, fg=YELLOW,
                                     font=("Consolas", 11, "bold"), width=4)
        self._up_q_label.pack(side="right")
        tk.Scale(qrow, from_=30, to=100, orient="horizontal",
                 variable=self._up_quality, bg=BG2, fg=FG,
                 troughcolor=BG, highlightthickness=0,
                 command=lambda v: self._up_q_label.config(text=v)).pack(
                     fill="x", side="left", expand=True)

        # 정보
        tk.Label(left, text="모델: Real-ESRGAN x4plus\n가속: Intel Arc DirectML\n"
                             "320×240 → 1280×960\n장당 약 11초",
                 bg=BG2, fg=YELLOW, font=("Consolas", 8), justify="left").pack(
                     anchor="w", padx=10, pady=8)

        # 버튼
        bf = self._section(left, "")
        self._up_btn = tk.Button(bf, text="업스케일 시작", command=self._start_upscale,
                  bg=GREEN, fg=BG, font=("Segoe UI", 10, "bold"),
                  relief="flat", cursor="hand2", padx=8, pady=6)
        self._up_btn.pack(fill="x", padx=10, pady=2)
        tk.Button(bf, text="중지", command=self._stop_upscale,
                  bg=RED, fg=BG, font=("Segoe UI", 9),
                  relief="flat", cursor="hand2", padx=8, pady=4).pack(fill="x", padx=10, pady=2)

        self._up_info = tk.Label(left, text="", bg=BG2, fg=FG,
                                  font=("Consolas", 8), wraplength=260, justify="left")
        self._up_info.pack(anchor="w", padx=10, pady=4)

        # ── 오른쪽: 비교 패널 ──
        right = tk.Frame(content, bg=BG)
        right.pack(side="left", fill="both", expand=True)

        tk.Label(right, text="비교 미리보기 (원본 vs 업스케일)", bg=BG, fg=ACCENT,
                 font=("Segoe UI", 10, "bold")).pack(pady=(0,6))

        comp = tk.Frame(right, bg=BG)
        comp.pack(fill="both", expand=True)

        # 원본
        lf = tk.Frame(comp, bg=BG2)
        lf.pack(side="left", fill="both", expand=True, padx=(0,4))
        tk.Label(lf, text="원본", bg=BG2, fg=FG, font=("Segoe UI", 8)).pack()
        self._orig_label = tk.Label(lf, bg=BG2)
        self._orig_label.pack(expand=True)

        # 업스케일
        rf = tk.Frame(comp, bg=BG2)
        rf.pack(side="left", fill="both", expand=True, padx=(4,0))
        tk.Label(rf, text="AI 업스케일 x4", bg=BG2, fg=GREEN, font=("Segoe UI", 8)).pack()
        self._up_label = tk.Label(rf, bg=BG2)
        self._up_label.pack(expand=True)

    def _section(self, parent, title: str) -> tk.Frame:
        tk.Label(parent, text=title, bg=BG2, fg=ACCENT,
                 font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(12, 2))
        frame = tk.Frame(parent, bg=BG2)
        frame.pack(fill="x")
        return frame

    def _build_controls(self, parent):
        pad = dict(padx=10)

        tk.Label(parent, text="", bg=BG2).pack()

        # Folder selection
        sf = self._section(parent, "📂 폴더 설정")
        self._folder_entry(sf, "Photos 폴더:", self._photos_dir, self._browse_photos)
        self._folder_entry(sf, "출력 폴더:", self._output_dir, self._browse_output)

        # Image type
        tf = self._section(parent, "🖼  해상도 선택")
        options = [
            ("320×240  스크린 (F1024)", "1024"),
            ("720×480  TV 출력 (F1019)", "1019"),
            ("130×88   썸네일 (F1015)",  "1015"),
            ("50×41    미니 (F1036)",     "1036"),
        ]
        for text, val in options:
            tk.Radiobutton(tf, text=text, variable=self._type_var, value=val,
                           bg=BG2, fg=FG, selectcolor=BG, activebackground=BG2,
                           activeforeground=FG, font=("Consolas", 9),
                           command=self._on_type_change).pack(anchor="w", **pad)

        # Output format
        ff = self._section(parent, "💾 저장 형식")
        for fmt in ("JPEG", "PNG"):
            tk.Radiobutton(ff, text=fmt, variable=self._format_var, value=fmt,
                           bg=BG2, fg=FG, selectcolor=BG, activebackground=BG2,
                           activeforeground=FG).pack(anchor="w", side="left", **pad)

        # JPEG quality
        qf = self._section(parent, "🎚  JPEG 품질")
        qrow = tk.Frame(qf, bg=BG2)
        qrow.pack(fill="x", **pad)
        self._q_label = tk.Label(qrow, text="90", bg=BG2, fg=YELLOW,
                                  font=("Consolas", 11, "bold"), width=4)
        self._q_label.pack(side="right")
        tk.Scale(qrow, from_=30, to=100, orient="horizontal",
                 variable=self._quality_var, bg=BG2, fg=FG,
                 troughcolor=BG, highlightthickness=0,
                 command=lambda v: self._q_label.config(text=v)).pack(fill="x", side="left", expand=True)

        # Buttons
        bf = self._section(parent, "")
        tk.Button(bf, text="미리보기 로드", command=self._load_preview,
                  bg=ACCENT, fg=BG, font=("Segoe UI", 9, "bold"),
                  relief="flat", cursor="hand2", padx=8, pady=4).pack(fill="x", **pad, pady=2)
        self._conv_btn = tk.Button(bf, text="변환 시작", command=self._start_convert,
                  bg=GREEN, fg=BG, font=("Segoe UI", 10, "bold"),
                  relief="flat", cursor="hand2", padx=8, pady=6)
        self._conv_btn.pack(fill="x", **pad, pady=2)
        tk.Button(bf, text="중지", command=self._stop_convert,
                  bg=RED, fg=BG, font=("Segoe UI", 9),
                  relief="flat", cursor="hand2", padx=8, pady=4).pack(fill="x", **pad, pady=2)

        # Info label
        self._info_label = tk.Label(parent, text="", bg=BG2, fg=YELLOW,
                                     font=("Consolas", 8), wraplength=250, justify="left")
        self._info_label.pack(anchor="w", padx=10, pady=6)

    def _folder_entry(self, parent, label: str, var: tk.StringVar, cmd):
        row = tk.Frame(parent, bg=BG2)
        row.pack(fill="x", padx=8, pady=2)
        tk.Label(row, text=label, bg=BG2, fg=FG, font=("Segoe UI", 8),
                 width=10, anchor="w").pack(side="left")
        tk.Entry(row, textvariable=var, bg=BG, fg=FG, insertbackground=FG,
                 font=("Consolas", 8), relief="flat").pack(side="left", fill="x", expand=True)
        tk.Button(row, text="...", command=cmd, bg=BG2, fg=ACCENT,
                  relief="flat", cursor="hand2", padx=4).pack(side="right")

    def _build_preview(self, parent):
        # Header row with photo count
        top = tk.Frame(parent, bg=BG)
        top.pack(fill="x", pady=(0, 6))
        tk.Label(top, text="미리보기", bg=BG, fg=ACCENT,
                 font=("Segoe UI", 11, "bold")).pack(side="left")
        self._count_label = tk.Label(top, text="", bg=BG, fg=FG,
                                      font=("Segoe UI", 9))
        self._count_label.pack(side="right")

        # Scrollable canvas for thumbnails
        frame = tk.Frame(parent, bg=BG)
        frame.pack(fill="both", expand=True)

        self._canvas = tk.Canvas(frame, bg=BG, highlightthickness=0)
        vsb = ttk.Scrollbar(frame, orient="vertical", command=self._canvas.yview)
        self._canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        self._canvas.pack(side="left", fill="both", expand=True)

        self._thumb_frame = tk.Frame(self._canvas, bg=BG)
        self._canvas_window = self._canvas.create_window(
            (0, 0), window=self._thumb_frame, anchor="nw")
        self._thumb_frame.bind("<Configure>", self._on_frame_configure)
        self._canvas.bind("<Configure>", self._on_canvas_configure)
        self._canvas.bind_all("<MouseWheel>", self._on_mousewheel)

    def _build_status(self):
        sb = tk.Frame(self, bg=BG2, pady=6)
        sb.pack(fill="x", side="bottom")
        tk.Label(sb, textvariable=self._status_var, bg=BG2, fg=FG,
                 font=("Segoe UI", 9), anchor="w").pack(fill="x", padx=12, side="top")
        self._progress = ttk.Progressbar(sb, variable=self._progress_var,
                                          maximum=100, mode="determinate")
        self._progress.pack(fill="x", padx=12, pady=4)

    # ── Event Handlers ───────────────────────

    def _on_frame_configure(self, event):
        self._canvas.configure(scrollregion=self._canvas.bbox("all"))

    def _on_canvas_configure(self, event):
        self._canvas.itemconfig(self._canvas_window, width=event.width)

    def _on_mousewheel(self, event):
        self._canvas.yview_scroll(-1 * (event.delta // 120), "units")

    def _on_type_change(self):
        if self._images_meta:
            self._load_preview()

    def _browse_photos(self):
        d = filedialog.askdirectory(title="Photos 폴더 선택")
        if d:
            self._photos_dir.set(d)
            self._auto_detect()

    def _browse_output(self):
        d = filedialog.askdirectory(title="출력 폴더 선택")
        if d:
            self._output_dir.set(d)

    def _auto_detect(self):
        photos = self._photos_dir.get()
        db_path = os.path.join(photos, "Photo Database")
        thumbs = os.path.join(photos, "Thumbs")
        if os.path.exists(db_path) and os.path.exists(thumbs):
            self._thumbs_dir = thumbs
            self._set_status("Photo Database 파싱 중...")
            try:
                self._images_meta = parse_photo_database(db_path)
                total = max((len(v) for v in self._images_meta.values()), default=0)
                types_found = ", ".join(f"F{k}" for k in sorted(self._images_meta.keys()))
                self._info_label.config(
                    text=f"사진 {total}장 발견\n파일 타입: {types_found}")
                self._set_status(f"완료. {total}장 사진 로드됨.")
                if not self._output_dir.get():
                    self._output_dir.set(os.path.join(photos, "Converted"))
            except Exception as e:
                messagebox.showerror("오류", f"Photo Database 파싱 실패:\n{e}")
        else:
            self._set_status("Photo Database 또는 Thumbs 폴더를 찾을 수 없습니다.")

    def _set_status(self, msg: str):
        self._status_var.set(msg)
        self.update_idletasks()

    # ── Preview Loading ──────────────────────

    def _load_preview(self):
        if not self._thumbs_dir:
            photos = self._photos_dir.get()
            if photos:
                self._thumbs_dir = os.path.join(photos, "Thumbs")
                self._auto_detect()
                return
            messagebox.showwarning("경고", "먼저 Photos 폴더를 선택하세요.")
            return

        corr_id = int(self._type_var.get())
        if corr_id not in self._images_meta:
            messagebox.showwarning("경고", f"F{corr_id} 이미지를 찾을 수 없습니다.")
            return

        # Clear existing thumbnails
        for widget in self._thumb_frame.winfo_children():
            widget.destroy()
        self._tk_images.clear()

        meta_list = self._images_meta[corr_id]
        ithmb_files = find_ithmb_files(self._thumbs_dir, corr_id)
        if not ithmb_files:
            messagebox.showwarning("경고", f"F{corr_id} ithmb 파일이 없습니다.")
            return

        preview_count = min(len(meta_list), 100)  # 최대 100장 미리보기
        self._count_label.config(
            text=f"총 {len(meta_list)}장 (미리보기 {preview_count}장)")
        self._set_status("미리보기 생성 중...")

        threading.Thread(
            target=self._generate_previews,
            args=(meta_list, ithmb_files, corr_id, preview_count),
            daemon=True
        ).start()

    def _generate_previews(self, meta_list, ithmb_files, corr_id, count):
        col = row = 0
        thumb_w, thumb_h = 140, 100

        for i, meta in enumerate(meta_list[:count]):
            raw = read_image_bytes(ithmb_files, meta["offset"], meta["size"])
            if raw is None:
                continue

            # Skip fully black/empty images
            if not any(struct.unpack_from("<H", raw, j)[0] != 0
                       for j in range(0, min(200, len(raw)-1), 2)):
                continue

            try:
                img = decode_rgb565(raw, meta["width"], meta["height"])
                img.thumbnail((thumb_w - 4, thumb_h - 20))

                # Create thumbnail with label
                self.after(0, self._add_thumb, img, i + 1, col, row, thumb_w, thumb_h)
                col += 1
                if col >= PREVIEW_COLS:
                    col = 0
                    row += 1
            except Exception:
                pass

        pct = (count / len(meta_list)) * 100 if meta_list else 0
        self.after(0, self._set_status,
                   f"미리보기 완료 ({count}장 표시, 전체 {len(meta_list)}장)")

    def _add_thumb(self, img: Image.Image, idx: int, col: int, row: int,
                   cell_w: int, cell_h: int):
        cell = tk.Frame(self._thumb_frame, bg=BG2, relief="flat",
                        width=cell_w, height=cell_h)
        cell.grid(row=row, column=col, padx=3, pady=3, sticky="nw")
        cell.grid_propagate(False)

        tk_img = ImageTk.PhotoImage(img)
        self._tk_images.append(tk_img)

        lbl = tk.Label(cell, image=tk_img, bg=BG2)
        lbl.pack(pady=(3, 0))
        tk.Label(cell, text=f"#{idx}", bg=BG2, fg=FG,
                 font=("Consolas", 7)).pack()

    # ── Conversion ───────────────────────────

    def _start_convert(self):
        if self._converting:
            return
        photos = self._photos_dir.get()
        if not photos:
            messagebox.showwarning("경고", "Photos 폴더를 선택하세요.")
            return
        out_dir = self._output_dir.get()
        if not out_dir:
            messagebox.showwarning("경고", "출력 폴더를 선택하세요.")
            return
        if not self._images_meta:
            messagebox.showwarning("경고", "먼저 Photo Database를 로드하세요.")
            return

        corr_id = int(self._type_var.get())
        if corr_id not in self._images_meta:
            messagebox.showwarning("경고", f"F{corr_id} 이미지 없음.")
            return

        self._converting = True
        self._conv_btn.config(state="disabled")
        self._progress_var.set(0)

        threading.Thread(
            target=self._convert_thread,
            args=(corr_id, out_dir),
            daemon=True
        ).start()

    def _stop_convert(self):
        self._converting = False

    def _convert_thread(self, corr_id: int, out_dir: str):
        meta_list = self._images_meta[corr_id]
        ithmb_files = find_ithmb_files(self._thumbs_dir, corr_id)
        if not ithmb_files:
            self.after(0, messagebox.showerror, "오류", f"F{corr_id} 파일 없음")
            self._converting = False
            self.after(0, self._conv_btn.config, {"state": "normal"})
            return

        fmt = self._format_var.get()
        quality = self._quality_var.get()
        ext = ".jpg" if fmt == "JPEG" else ".png"

        sub_dir = os.path.join(out_dir, f"F{corr_id}_{meta_list[0]['width']}x{meta_list[0]['height']}")
        os.makedirs(sub_dir, exist_ok=True)

        total = len(meta_list)
        saved = 0
        skipped = 0

        for i, meta in enumerate(meta_list):
            if not self._converting:
                break

            progress = (i / total) * 100
            self.after(0, self._progress_var.set, progress)
            self.after(0, self._set_status,
                       f"변환 중... {i+1}/{total}  |  저장: {saved}  건너뜀: {skipped}")

            raw = read_image_bytes(ithmb_files, meta["offset"], meta["size"])
            if raw is None:
                skipped += 1
                continue

            # Skip empty (all-zero) images
            if not any(struct.unpack_from("<H", raw, j)[0] != 0
                       for j in range(0, min(200, len(raw)-1), 2)):
                skipped += 1
                continue

            try:
                img = decode_rgb565(raw, meta["width"], meta["height"])
                out_path = os.path.join(sub_dir, f"photo_{i+1:04d}{ext}")
                if fmt == "JPEG":
                    img.save(out_path, "JPEG", quality=quality, optimize=True)
                else:
                    img.save(out_path, "PNG", optimize=True)
                saved += 1
            except Exception:
                skipped += 1

        self._converting = False
        self.after(0, self._progress_var.set, 100)
        self.after(0, self._conv_btn.config, {"state": "normal"})
        self.after(0, self._set_status,
                   f"완료!  저장: {saved}장  건너뜀: {skipped}장  →  {sub_dir}")
        self.after(0, messagebox.showinfo, "변환 완료",
                   f"저장된 사진: {saved}장\n건너뜀: {skipped}장\n\n저장 위치:\n{sub_dir}")

    # ── Upscale ───────────────────────────────

    def _browse_up_input(self):
        d = filedialog.askdirectory(title="업스케일할 사진 폴더 선택")
        if d:
            self._up_input_dir.set(d)
            # Auto-set output dir if not already set
            if not self._up_output_dir.get():
                parent = os.path.dirname(d.rstrip("/\\"))
                folder_name = os.path.basename(d.rstrip("/\\"))
                self._up_output_dir.set(os.path.join(parent, folder_name + "_x4"))

    def _browse_up_output(self):
        d = filedialog.askdirectory(title="업스케일 결과 저장 폴더 선택")
        if d:
            self._up_output_dir.set(d)

    def _start_upscale(self):
        if self._upscaling:
            return
        in_dir = self._up_input_dir.get()
        out_dir = self._up_output_dir.get()
        if not in_dir or not os.path.isdir(in_dir):
            messagebox.showwarning("경고", "유효한 입력 폴더를 선택하세요.")
            return
        if not out_dir:
            messagebox.showwarning("경고", "출력 폴더를 선택하세요.")
            return
        if not os.path.exists(ONNX_PATH):
            messagebox.showerror("오류", f"ONNX 모델 없음:\n{ONNX_PATH}")
            return

        os.makedirs(out_dir, exist_ok=True)
        self._upscaling = True
        self._up_btn.config(state="disabled")
        self._progress_var.set(0)

        threading.Thread(
            target=self._upscale_thread,
            args=(in_dir, out_dir, self._up_quality.get()),
            daemon=True
        ).start()

    def _stop_upscale(self):
        self._upscaling = False

    def _upscale_thread(self, in_dir: str, out_dir: str, quality: int):
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
        files = sorted(
            f for f in os.listdir(in_dir)
            if os.path.splitext(f)[1].lower() in exts
        )
        total = len(files)
        if total == 0:
            self.after(0, messagebox.showwarning, "경고", "이미지 파일이 없습니다.")
            self._upscaling = False
            self.after(0, self._up_btn.config, {"state": "normal"})
            return

        done = 0
        errors = 0

        for i, fname in enumerate(files):
            if not self._upscaling:
                break

            self.after(0, self._progress_var.set, (i / total) * 100)
            self.after(0, self._set_status,
                       f"업스케일 중... {i+1}/{total}  완료:{done}  오류:{errors}")
            self.after(0, self._up_info.config,
                       {"text": f"처리 중: {fname}\n{i+1} / {total}"})

            src_path = os.path.join(in_dir, fname)
            stem, _ = os.path.splitext(fname)
            dst_path = os.path.join(out_dir, stem + ".jpg")

            try:
                orig = Image.open(src_path).convert("RGB")
                upscaled = upscale_image(orig)
                upscaled.save(dst_path, "JPEG", quality=quality, optimize=True)
                done += 1

                # Update comparison preview (last processed image)
                self.after(0, self._update_comparison, orig, upscaled)
            except Exception as e:
                errors += 1
                self.after(0, self._up_info.config,
                           {"text": f"오류: {fname}\n{e}"})

        self._upscaling = False
        self.after(0, self._progress_var.set, 100)
        self.after(0, self._up_btn.config, {"state": "normal"})
        self.after(0, self._set_status,
                   f"업스케일 완료!  {done}/{total}장  오류:{errors}  →  {out_dir}")
        self.after(0, self._up_info.config,
                   {"text": f"완료: {done}/{total}장\n오류: {errors}장\n→ {out_dir}"})
        self.after(0, messagebox.showinfo, "업스케일 완료",
                   f"완료: {done}장\n오류: {errors}장\n\n저장 위치:\n{out_dir}")

    def _update_comparison(self, orig: Image.Image, upscaled: Image.Image):
        """비교 패널 업데이트 (메인 스레드에서 호출)."""
        # Fit images to label area (~400px wide each side)
        def fit(img, max_w=400, max_h=300):
            img_copy = img.copy()
            img_copy.thumbnail((max_w, max_h), Image.LANCZOS)
            return ImageTk.PhotoImage(img_copy)

        tk_orig = fit(orig)
        tk_up = fit(upscaled)

        # Keep references to prevent GC
        self._tk_orig = tk_orig
        self._tk_up = tk_up

        self._orig_label.config(image=tk_orig)
        self._up_label.config(image=tk_up)


# ─────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    app = IthmConverter()
    # Auto-load default Photos directory
    default = r"C:\Users\atime\OneDrive\바탕 화면\Photos"
    if os.path.exists(default):
        app._photos_dir.set(default)
        app._auto_detect()
    app.mainloop()
