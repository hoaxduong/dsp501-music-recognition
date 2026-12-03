"""Local desktop client for the DSP501 recording index."""

import json
import sys
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from threading import Event
from tkinter import filedialog, ttk

import numpy as np
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "prototypes"))

from audio_input import MAX_BYTES, MAX_SECONDS, decode_audio
from fingerprint import SR, fingerprints, spectrum
from loudio_fingerprints import FORMAT, INDEX_FILE, CompactIndex, token_digest


BACKGROUND = "#101411"
SURFACE = "#191f1a"
BORDER = "#344137"
TEXT = "#f5f8ed"
MUTED = "#b3beb0"
ACCENT = "#d9fb82"
ON_ACCENT = "#17210b"


def identify(index, wave):
    if not SR <= len(wave) <= MAX_SECONDS * SR or not np.isfinite(wave).all():
        raise ValueError("Choose a valid audio clip at least one second long.")
    pairs = [
        (f"{token_digest(key):016x}", frame)
        for key, frame in fingerprints(np.abs(spectrum(wave)[2]))
    ]
    if len(pairs) > 16_000:
        raise ValueError("The clip generated too many fingerprints. Try a shorter clip.")
    payload = json.dumps(
        {"format": FORMAT, "samples": len(wave), "pairs": pairs}, separators=(",", ":")
    ).encode()
    return index.recognize(payload)


def load_clip(path):
    with Path(path).open("rb") as file:
        audio = file.read(MAX_BYTES + 1)
    if len(audio) > MAX_BYTES:
        raise ValueError("Choose a file up to 20 MB.")
    return decode_audio(audio)


def record_clip(seconds, cancelled):
    import sounddevice as sd

    try:
        rate = round(sd.query_devices(kind="input")["default_samplerate"])
        captured = np.empty(seconds * rate, dtype=np.float32)
        with sd.InputStream(samplerate=rate, channels=1, dtype="float32") as stream:
            block_size = max(1, rate // 10)
            for start in range(0, len(captured), block_size):
                if cancelled.is_set():
                    raise InterruptedError("Recording stopped.")
                end = min(start + block_size, len(captured))
                block, overflowed = stream.read(end - start)
                if overflowed:
                    raise ValueError("The microphone dropped samples. Try recording again.")
                captured[start:end] = block[:, 0]
    except sd.PortAudioError as error:
        raise ValueError(
            "Could not access the microphone. Check your system input device and permissions."
        ) from error
    ratio = Fraction(SR, rate)
    return resample_poly(captured, ratio.numerator, ratio.denominator)[: MAX_SECONDS * SR]


class DesktopApp:
    def __init__(self, root, index):
        self.root = root
        self.index = index
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.cancelled = Event()
        self.duration = tk.StringVar(value="10")
        self.status = tk.StringVar(value="Ready")
        self.title = tk.StringVar(value="No clip analyzed yet")
        self.detail = tk.StringVar(value="")
        root.title("Music Recognition · DSP501")
        root.configure(background=BACKGROUND)
        root.geometry("848x556")
        root.minsize(680, 540)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.configure_styles()

        page = tk.Frame(root, background=BACKGROUND, padx=28, pady=24)
        page.pack(fill="both", expand=True)
        self.label(page, "DSP501", color=ACCENT, size=11, bold=True).pack(anchor="w")
        self.label(page, "Music Recognition", size=34, bold=True).pack(anchor="w")
        self.label(page, "Identify music from a short clip.", color=MUTED).pack(
            anchor="w", pady=(3, 19)
        )
        self.label(
            page, f"{len(index.titles)} indexed recordings  ·  On-device recognition",
            color=MUTED, size=11,
        ).pack(side="bottom", anchor="w", pady=(12, 0))

        content = tk.Frame(page, background=BACKGROUND)
        content.pack(fill="both", expand=True)
        content.columnconfigure((0, 1), weight=1, uniform="card")
        content.rowconfigure(0, weight=1)
        recorder = self.card(content)
        recorder.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.label(recorder, "Microphone", size=15, bold=True).pack(anchor="w")
        artwork = tk.Canvas(recorder, background=SURFACE, height=136, highlightthickness=0)
        artwork.pack(fill="x", expand=True, pady=(4, 8))
        artwork.bind("<Configure>", self.draw_recorder)
        self.record = ttk.Button(
            recorder, text="Record audio", style="Record.TButton", command=self.record_audio
        )
        self.record.pack(fill="x")

        controls = tk.Frame(recorder, background=SURFACE)
        controls.pack(pady=(12, 0))
        self.label(controls, "Clip length", color=MUTED, size=11).pack(side="left", padx=(0, 8))
        self.length_buttons = []
        for seconds in ("5", "10", "15"):
            button = ttk.Radiobutton(
                controls,
                text=f"{seconds} s",
                variable=self.duration,
                value=seconds,
                style="Duration.Toolbutton",
                takefocus=True,
            )
            button.pack(side="left", padx=3)
            self.length_buttons.append(button)
        self.status_label = self.label(
            recorder, color=ACCENT, size=11, textvariable=self.status, wraplength=250
        )
        self.status_label.pack(pady=(10, 0))

        output = tk.Frame(content, background=BACKGROUND)
        output.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        file_card = self.card(output)
        file_card.pack(fill="x", pady=(0, 14))
        self.label(file_card, "Audio file", size=15, bold=True).pack(anchor="w")
        self.label(
            file_card, f"Uses the first {MAX_SECONDS} seconds of the file.", color=MUTED, size=11
        ).pack(anchor="w", pady=(3, 12))
        self.upload = ttk.Button(
            file_card, text="Choose audio file", style="File.TButton", command=self.choose
        )
        self.upload.pack(fill="x")

        result = self.card(output)
        result.pack(fill="both", expand=True)
        self.label(result, "Identification result", color=ACCENT, size=11, bold=True).pack(
            anchor="w"
        )
        title_label = self.label(result, textvariable=self.title, size=22, bold=True)
        title_label.pack(anchor="w", pady=(8, 5))
        detail_label = self.label(result, textvariable=self.detail, color=MUTED)
        detail_label.pack(anchor="w")

        def wrap_result(event):
            width = max(1, event.width - 40)
            title_label.configure(wraplength=width)
            detail_label.configure(wraplength=width)

        result.bind("<Configure>", wrap_result)

    @staticmethod
    def label(parent, text="", *, color=TEXT, size=12, bold=False, **options):
        return tk.Label(
            parent, text=text, background=parent.cget("background"), foreground=color,
            font=("TkDefaultFont", size, "bold" if bold else "normal"), justify="left",
            padx=0, pady=0, **options,
        )

    @staticmethod
    def card(parent):
        return tk.Frame(
            parent, background=SURFACE, highlightbackground=BORDER, highlightthickness=1,
            padx=18, pady=16,
        )

    def configure_styles(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(
            "Record.TButton", background=ACCENT, foreground=ON_ACCENT, padding=(12, 9),
            font=("TkDefaultFont", 13, "bold"), bordercolor=ACCENT, focuscolor=ON_ACCENT,
        )
        style.map(
            "Record.TButton",
            background=[("disabled", "#33432b"), ("pressed", "#a8ce58"), ("active", "#e5ffad")],
            foreground=[("disabled", MUTED)],
            bordercolor=[("disabled", BORDER), ("focus", TEXT)],
        )

        for name, padding in (("File.TButton", (12, 8)), ("Duration.Toolbutton", (8, 5))):
            style.configure(
                name, background="#263327", foreground=TEXT, bordercolor=BORDER,
                lightcolor=BORDER, darkcolor=BORDER, focuscolor=ACCENT,
                font=("TkDefaultFont", 11, "bold"), padding=padding,
            )
            style.map(
                name,
                background=[
                    ("disabled", SURFACE), ("selected", "#405630"),
                    ("pressed", "#354b2e"), ("active", "#334535"),
                ],
                foreground=[("disabled", MUTED), ("selected", ACCENT)],
                bordercolor=[("focus", ACCENT), ("selected", "#759552")],
            )

    @staticmethod
    def draw_recorder(event):
        canvas = event.widget
        canvas.delete("all")
        center_x, center_y = event.width / 2, event.height / 2
        heights = (8, 14, 22, 12, 31, 19, 43, 26, 37, 14)
        for index, height in enumerate(heights + heights[::-1], 1):
            x = event.width * index / (2 * len(heights) + 1)
            canvas.create_line(
                x, center_y - height / 2, x, center_y + height / 2,
                width=2, fill="#485d40", capstyle="round",
            )
        for radius, fill, outline in (
            (63, "#1e291c", "#415139"),
            (49, "#283622", "#5e7249"),
            (36, ACCENT, ACCENT),
        ):
            canvas.create_oval(
                center_x - radius, center_y - radius, center_x + radius, center_y + radius,
                fill=fill, outline=outline,
            )
        for offset, height in zip((-14, -7, 0, 7, 14), (14, 22, 30, 22, 14)):
            x = center_x + offset
            canvas.create_line(
                x, center_y - height / 2, x, center_y + height / 2,
                width=3, fill=ON_ACCENT, capstyle="round",
            )

    def set_status(self, text, color):
        self.status.set(text)
        self.status_label.configure(foreground=color)

    def set_busy(self, busy):
        state = "disabled" if busy else "!disabled"
        for button in (self.upload, self.record, *self.length_buttons):
            button.state([state])

    def choose(self):
        path = filedialog.askopenfilename(
            parent=self.root,
            filetypes=[
                ("Audio files", ("*.wav", "*.mp3", "*.flac", "*.ogg", "*.m4a", "*.webm")),
                ("All files", "*"),
            ]
        )
        if path:
            self.analyze(load_clip, path, status="Analyzing audio file…")

    def record_audio(self):
        seconds = int(self.duration.get())
        self.analyze(
            lambda duration: record_clip(duration, self.cancelled),
            seconds,
            status=f"Recording for {seconds} seconds…",
        )

    def analyze(self, source, argument, *, status):
        self.set_status(status, ACCENT)
        self.title.set("Processing clip…")
        self.detail.set("")
        self.set_busy(True)
        future = self.executor.submit(lambda: identify(self.index, source(argument)))
        self.poll(future)

    def poll(self, future):
        if not future.done():
            self.root.after(100, self.poll, future)
            return
        try:
            seconds, result = future.result()
            match = result["match"]
            self.title.set(match["title"] if match else "No reliable match")
            detail = f"{seconds:.2f} s analyzed · {result['tokens']:,} spectral peak pairs"
            if match:
                offset = max(0, match["seconds"])
                detail += f"\nEstimated start {offset:g} s"
            self.detail.set(detail)
            self.set_status("Ready", ACCENT)
        except (ValueError, OSError, ImportError) as error:
            self.title.set("Could not analyze audio")
            self.detail.set(str(error))
            self.set_status("Try again", "#ffc6a5")
        finally:
            self.set_busy(False)

    def close(self):
        self.cancelled.set()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    DesktopApp(window, CompactIndex(INDEX_FILE))
    window.mainloop()
