#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["crisperwhisper[transformers]>=2.1.0", "numpy"]
# ///
"""Verbatim word timestamps with CrisperWhisper, for filler and pause removal.

Writes raw/NAME-raw.words.json: [{"start", "end", "word"}, ...] in raw seconds, fillers as [UM]/[UH].
The audio is transcribed in ~5 minute chunks split at quiet points. Finished chunks are kept in
survey/NAME-words/, so an interrupted run resumes where it stopped.
Runs on a CUDA GPU or Apple Silicon (MPS) if there is one, else on the CPU, which is much slower.
About half real time on an M1 Pro.

The CrisperWhisper weights are under a non-commercial research license (Nyra Health).
"""

import argparse
import itertools
import json
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SR = 16000
CHUNK = 300.0  # seconds
SLACK = 20.0  # look this far around each chunk boundary for a quiet point


def quiet_boundaries(audio: np.ndarray) -> list[float]:
    """Chunk boundaries at the quietest 300 ms near every multiple of CHUNK."""
    hop = SR // 100
    n = len(audio) // hop
    level = (audio[: n * hop].reshape(n, hop) ** 2).mean(axis=1)
    smooth = np.convolve(level, np.ones(30) / 30, mode="same")
    cuts, total = [0.0], len(audio) / SR
    while cuts[-1] + CHUNK + SLACK < total:
        lo = int((cuts[-1] + CHUNK - SLACK) * 100)
        hi = int((cuts[-1] + CHUNK + SLACK) * 100)
        cuts.append((lo + int(np.argmin(smooth[lo:hi]))) / 100)
    return [*cuts, total]


def pick_device(requested: str) -> tuple[str, str]:
    """(device, compute_type): the first of CUDA, MPS and CPU that is available, unless one is requested."""
    import torch

    if requested == "auto":
        if torch.cuda.is_available():
            requested = "cuda"
        elif torch.backends.mps.is_available():
            requested = "mps"
        else:
            requested = "cpu"
    # float16 is slow or unsupported for many CPU ops
    return requested, "float32" if requested == "cpu" else "float16"


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("name", help="recording NAME (edits/NAME.toml)")
    ap.add_argument(
        "--force", action="store_true", help="replace an existing words.json"
    )
    ap.add_argument(
        "--device",
        choices=["auto", "cuda", "mps", "cpu"],
        default="auto",
        help="where to run the model (default: auto, the first of cuda, mps, cpu)",
    )
    args = ap.parse_args()

    name = Path(args.name).name.removesuffix(".toml")
    language = tomllib.loads((ROOT / "edits" / f"{name}.toml").read_text())["language"]
    raw = ROOT / "raw" / f"{name}-raw"
    out = Path(f"{raw}.words.json")
    if out.exists() and not args.force:
        print(f"{out.name} exists. Rerun with --force to replace it.", file=sys.stderr)
        return 1
    src = next(p for p in (Path(f"{raw}.m4a"), Path(f"{raw}.mp4")) if p.exists())
    work = ROOT / "survey" / f"{name}-words"
    work.mkdir(parents=True, exist_ok=True)

    pcm = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(src), "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    audio = np.frombuffer(pcm, np.int16)
    bounds = quiet_boundaries(audio.astype(np.float32) / 32768)

    from crisperwhisper import CrisperWhisperModel  # slow import, only when needed

    model = None
    words = []
    for k, (a, b) in enumerate(itertools.pairwise(bounds)):
        part = work / f"{k:03}-{a:.2f}.json"
        if not part.exists():
            if model is None:
                device, compute_type = pick_device(args.device)
                print(f"loading CrisperWhisper on {device}", file=sys.stderr)
                model = CrisperWhisperModel(
                    backend="transformers", device=device, compute_type=compute_type
                )
            wav = work / "chunk.wav"
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "-",
                 "-c:a", "pcm_s16le", str(wav)],
                input=audio[int(a * SR) : int(b * SR)].tobytes(), check=True,
            )  # fmt: skip
            t0 = time.time()
            res = model.transcribe(
                str(wav), language=language, mode="verbatim", word_timestamps=True
            )
            chunk = [
                {
                    "start": round(a + w.start, 3),
                    "end": round(a + w.end, 3),
                    "word": w.word.strip(),
                }
                for w in res.words
            ]
            part.write_text(json.dumps(chunk, ensure_ascii=False))
            wav.unlink()
            print(
                f"chunk {k + 1}/{len(bounds) - 1} ({a:.0f}-{b:.0f} s) in {time.time() - t0:.0f} s",
                file=sys.stderr,
            )
        words += json.loads(part.read_text())
    out.write_text(json.dumps(words, ensure_ascii=False, indent=0) + "\n")
    print(
        f"{len(words)} words, {sum(w['word'].strip('.,') in ('[UM]', '[UH]') for w in words)} fillers -> {out.name}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
