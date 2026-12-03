"""Convert the existing digest-only index into a binary mobile asset."""

import json
from pathlib import Path
from struct import pack

import numpy as np

MOBILE = Path(__file__).resolve().parents[1]
SOURCE = MOBILE.parents[1] / "prototypes/fingerprint_assets/loudio-index.npz"
TARGET = MOBILE / "assets/recording-index.bin"


def main():
    with np.load(SOURCE, allow_pickle=False) as catalog:
        if catalog["format"].item() != "dsp501-peak-pairs-v2":
            raise ValueError("The source index uses an unsupported fingerprint format.")
        keys = catalog["digests"].astype("<u8", copy=False)
        starts = catalog["starts"].astype("<u4", copy=False)
        postings = catalog["postings"].astype("<u2", copy=False)
        titles = catalog["titles"].tolist()
        names = json.dumps(titles, ensure_ascii=False, separators=(",", ":")).encode()
    if len(starts) != len(keys) + 1 or postings.shape != (int(starts[-1]), 2):
        raise ValueError("The source index has inconsistent ranges.")
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    with TARGET.open("wb") as output:
        output.write(
            pack("<8sIIII", b"DSP501V1", len(keys), len(postings), len(titles), len(names))
        )
        output.write(keys.tobytes())
        output.write(starts.tobytes())
        output.write(postings.tobytes())
        output.write(names)
    print(f"Bundled {len(titles)} recordings from the fingerprint index.")


if __name__ == "__main__":
    main()
