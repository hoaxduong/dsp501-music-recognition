# Desktop and mobile clients

Both clients use the project's fingerprint index to identify short clips on
the device. The index contains the first 45 seconds of 100 recordings in
fingerprint form. Matching uses spectral peak pairs and time-offset voting.
A result shows the recording, the estimated start time, and the number of
fingerprint pairs.

## Desktop

From the repository root, use a Python installation with Tkinter:

```sh
uv run --no-project --python 3.11 --with-requirements apps/desktop/requirements.txt \
  python apps/desktop/main.py
```

Choose an audio file or record 5, 10, or 15 seconds through the default
microphone. WAV, MP3, FLAC, and Ogg support depends on libsndfile. FFmpeg is
used for formats the local Python decoder cannot read. The operating system
may prompt for microphone access. On Linux, Tkinter and PortAudio may need
to be installed through the system package manager.

## Android and iOS

From the repository root:

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python numpy
cd apps/mobile
npm ci
DSP501_PYTHON=../../.venv/bin/python npm start
```

Open the project in Expo Go using the terminal QR code, or press
`a` or `i` when an Android emulator or iOS simulator is available. Use an
Expo Go build that supports this project's Expo SDK 58. On Windows, use
`.venv\Scripts\python.exe` for the Python environment path and set
`DSP501_PYTHON` after changing to `apps/mobile`.

The mobile screen accepts audio files and records a 10-second query using
the native microphone. Format support follows WebKit on iOS and Android
System WebView. WAV and MP3 are good formats to try. The clients process up
to 15 seconds from each file and accept files up to 20 MB.

### Build verification

```sh
DSP501_PYTHON=../../.venv/bin/python npm run prepare:assets
npm run typecheck
npm run lint
DSP501_PYTHON=../../.venv/bin/python npm run export
```

The Expo project generates the mobile index from the existing NPZ file and
bundles it as an asset. The bundled index contains hashes, positions, and
display titles. The app reads the selected or recorded audio locally.
