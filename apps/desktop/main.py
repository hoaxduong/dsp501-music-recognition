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
        self.detail = tk.StringVar(value="Choose a file or record audio to see the result.")
        root.title("Music Recognition · DSP501")
        root.geometry("640x460")
        root.minsize(490, 430)
        root.protocol("WM_DELETE_WINDOW", self.close)

        page = ttk.Frame(root, padding=32)
        page.pack(fill="both", expand=True)
        ttk.Label(page, text="Music Recognition", font=("TkDefaultFont", 22, "bold")).pack(
            anchor="w"
        )
        ttk.Label(
            page, text=f"{len(index.titles)} indexed recordings · On-device recognition"
        ).pack(anchor="w", pady=(7, 24))

        inputs = ttk.Labelframe(page, text="Audio input", padding=14)
        inputs.pack(fill="x")
        ttk.Label(
            inputs, text="Use the first 15 seconds of a file or record a short excerpt."
        ).pack(anchor="w", pady=(0, 12))
        controls = ttk.Frame(inputs)
        controls.pack(fill="x")
        self.upload = ttk.Button(controls, text="Choose audio file", command=self.choose)
        self.upload.pack(side="left")
        self.record = ttk.Button(controls, text="Record audio", command=self.record_audio)
        self.record.pack(side="left", padx=(10, 8))
        self.length = ttk.Combobox(
            controls,
            textvariable=self.duration,
            values=("5", "10", "15"),
            width=4,
            state="readonly",
        )
        self.length.pack(side="left")
        ttk.Label(controls, text="seconds").pack(side="left", padx=(5, 0))
        ttk.Label(inputs, textvariable=self.status).pack(anchor="w", pady=(13, 0))

        result = ttk.Labelframe(page, text="Identification result", padding=14)
        result.pack(fill="x", pady=(20, 0))
        ttk.Label(
            result, textvariable=self.title, font=("TkDefaultFont", 14, "bold"), wraplength=450
        ).pack(anchor="w")
        ttk.Label(result, textvariable=self.detail, wraplength=450).pack(anchor="w", pady=(6, 0))

    def choose(self):
        path = filedialog.askopenfilename(
            filetypes=[
                ("Audio files", ("*.wav", "*.mp3", "*.flac", "*.ogg", "*.m4a", "*.webm")),
                ("All files", "*"),
            ]
        )
        if path:
            self.analyze(load_clip, path, status=f"Analyzing {Path(path).name}…")

    def record_audio(self):
        seconds = int(self.duration.get())
        self.analyze(
            lambda duration: record_clip(duration, self.cancelled),
            seconds,
            status=f"Recording for {seconds} seconds…",
        )

    def analyze(self, source, argument, *, status):
        self.status.set(status)
        self.title.set("Analyzing audio")
        self.detail.set("")
        self.upload.state(["disabled"])
        self.record.state(["disabled"])
        self.length.state(["disabled"])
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
                detail += f" · Estimated start {offset:g} s"
            self.detail.set(detail)
            self.status.set("Ready")
        except (ValueError, OSError, ImportError) as error:
            self.title.set("Could not analyze audio")
            self.detail.set(str(error))
            self.status.set("Try again")
        finally:
            self.upload.state(["!disabled"])
            self.record.state(["!disabled"])
            self.length.state(["!disabled"])

    def close(self):
        self.cancelled.set()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    DesktopApp(window, CompactIndex(INDEX_FILE))
    window.mainloop()
