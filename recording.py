#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow>=11", "numpy>=2"]
# ///
"""Turn a raw Zoom workshop recording into trimmed, masked, subtitled and chaptered videos.

Every step reads one edit config, edits/NAME.toml, given as NAME or as a path.
All times in it are raw-recording positions. Inputs come from raw/NAME-raw.{mp4,m4a,srt},
results go to output/, and working files to preview/ and survey/.

  transcribe  Whisper transcript of the raw audio (RAW.srt). Run once per recording.
  survey      Slide titles at each slide change (for chapters) and a mosaic of the Zoom panel (for masks).
  preview     Short clips around each cut and a still per banner, in ./preview/.
  encode      output/NAME-1080p.mp4 and -720p.mp4, plus NAME.srt, NAME.vtt, NAME-chapters.vtt.
  cleanup     Filler and pause cuts from crisper.py's word timestamps, the audio and the screen ([cleanup] in the config).
  subtitles   After changing subtitle fixes or edits: rewrite the subtitles in place, without re-encoding.
  check       Verify the encoded files against the config.
"""

import argparse
import functools
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
WHISPER_MODELS = Path.home() / ".cache/whisper-cpp"
BANNER_FILL = (254, 240, 230, 245)
BANNER_ACCENT = (250, 133, 55)
BANNER_TITLE = (196, 92, 20)
BANNER_TEXT = (66, 66, 66)
FADE = 0.02  # seconds of audio crossfade at each cut, against clicks and dips
RENDITIONS = [("1080", "22"), ("720", "23")]  # height, x264 CRF
LANGUAGES = {
    "de": ("ger", "deu"),
    "en": ("eng", "eng"),
}  # track tag (ISO 639-2), tesseract


class ConfigError(Exception):
    pass


def seconds(stamp: str) -> float:
    h, m, s = stamp.replace(",", ".").split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def stamp(t: float, sep: str = ".") -> str:
    ms = round(t * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02}{sep}{ms:03}"


@dataclass
class Timeline:
    """Maps raw-recording time onto the edited video, which keeps only `segments`."""

    segments: list[tuple[float, float]]

    @property
    def duration(self) -> float:
        return sum(b - a for a, b in self.segments)

    def offsets(self):
        off = 0.0
        for a, b in self.segments:
            yield a, b, off
            off += b - a

    def edited(self, t: float) -> float | None:
        """Edited time of raw `t`. Inside a cut, snaps to the start of the next kept stretch."""
        for a, b, off in self.offsets():
            if t < a:
                return off
            if t <= b:
                return off + t - a
        return None

    def clip(self, start: float, end: float):
        """Edited (start, end) pieces of a raw interval."""
        for a, b, _ in self.raw_clip(start, end):
            yield self.edited(a), self.edited(b)

    def raw_clip(self, start: float, end: float):
        """Raw (start, end, segment index) pieces of a raw interval that are kept."""
        for i, (a, b) in enumerate(self.segments):
            s, e = max(start, a), min(end, b)
            if e > s:
                yield s, e, i

    def without(
        self, cuts: list[tuple[float, float]], min_keep: float = 0.08
    ) -> "Timeline":
        """This timeline minus the raw intervals `cuts`. Slivers shorter than `min_keep` go too."""
        kept = []
        for a, b in self.segments:
            t = a
            for s, e in cuts:
                if e <= t or s >= b:
                    continue
                if s - t >= min_keep:
                    kept.append((t, s))
                t = max(t, e)
            if b - t >= min_keep:
                kept.append((t, b))
        return Timeline(kept)


@dataclass
class Config:
    path: Path
    name: str
    raw: Path  # basename of RAW.mp4 / RAW.m4a / RAW.srt
    language: str
    timeline: Timeline
    masks: list[dict]
    banners: list[dict]
    banner_font: str
    chapters: list[tuple[float, str]]
    subtitle_fixes: list[tuple[re.Pattern, str]]
    subtitle_edits: dict[float, str] = field(default_factory=dict)
    transcribe: dict = field(default_factory=dict)
    survey: dict = field(default_factory=dict)
    cleanup: dict | None = (
        None  # [cleanup] table; None means no filler or pause removal
    )
    cleaned: Timeline | None = None  # timeline minus the cleanup cuts, once loaded
    variant: str = (
        ""  # suffix that keeps experimental output apart from the known-good files
    )

    @property
    def edit(self) -> Timeline:
        """The timeline the output follows: config segments, minus cleanup cuts if applied."""
        return self.cleaned or self.timeline

    @property
    def dir(self) -> Path:
        return ROOT

    @property
    def label(self) -> str:
        return f"{self.name}-{self.variant}" if self.variant else self.name

    @property
    def out(self) -> Path:
        return ROOT / "output" / self.label

    @property
    def poster(self) -> Path | None:
        """Optional still shown before playback, e.g. the deck's title slide."""
        return next(
            (
                p
                for e in ("png", "jpg")
                if (p := ROOT / "raw" / f"{self.name}-poster.{e}").exists()
            ),
            None,
        )


KNOWN_KEYS = {
    "subtitle_edits",
    "language",
    "segments",
    "masks",
    "banners",
    "banner_font",
    "chapters",
    "subtitle_fixes",
    "transcribe",
    "survey",
    "cleanup",
}
CLEANUP_DEFAULTS = {"fillers": True, "max_pause": 2.0, "pause_to": 1.0, "keep": []}


def resolve_config(arg: str) -> Path:
    """NAME means edits/NAME.toml, anything ending in .toml is a path."""
    return Path(arg) if arg.endswith(".toml") else ROOT / "edits" / f"{arg}.toml"


def load_config(path: Path) -> Config:
    """Read and validate an edit config, so later steps can trust it."""
    if not path.is_file():
        known = ", ".join(sorted(p.stem for p in (ROOT / "edits").glob("*.toml")))
        raise ConfigError(
            f"Config '{path}' not found. Known recordings: {known or 'none'}."
        )
    try:
        cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from None

    unknown = cfg.keys() - KNOWN_KEYS
    if unknown:
        raise ConfigError(
            f"{path}: unknown key(s) {', '.join(sorted(unknown))}. Known: {', '.join(sorted(KNOWN_KEYS))}."
        )

    def need(key):
        if key not in cfg:
            raise ConfigError(f"{path}: missing key '{key}'.")
        return cfg[key]

    def time(value, what):
        try:
            return seconds(value)
        except ValueError:
            raise ConfigError(
                f"{path}: {what} '{value}' is not HH:MM:SS.mmm."
            ) from None

    language = need("language")
    if language not in LANGUAGES:
        raise ConfigError(
            f"{path}: language '{language}' unknown. Use one of {', '.join(LANGUAGES)}."
        )

    segments = [
        (time(a, "segment start"), time(b, "segment end")) for a, b in need("segments")
    ]
    for (a, b), nxt in zip(segments, segments[1:] + [(math.inf, math.inf)]):
        if not a < b <= nxt[0]:
            raise ConfigError(
                f"{path}: segment {stamp(a)}–{stamp(b)} is empty, reversed or overlaps the next one."
            )

    for m in cfg.get("masks", []):
        if not {"x", "y", "w", "h"} <= m.keys() or ("from" in m) != ("to" in m):
            raise ConfigError(
                f"{path}: mask {m} needs x, y, w, h, and either both or neither of from/to."
            )
    for b in cfg.get("banners", []):
        missing = {"from", "to", "x", "y", "title", "text"} - b.keys()
        if missing:
            raise ConfigError(
                f"{path}: banner '{b.get('title', '?')}' is missing {', '.join(sorted(missing))}."
            )

    fixes = []
    for pattern, repl in cfg.get("subtitle_fixes", []):
        try:
            fixes.append((re.compile(pattern), repl))
        except re.error as e:
            raise ConfigError(
                f"{path}: subtitle fix '{pattern}' is not a valid regex: {e}."
            ) from None

    cleanup = cfg.get("cleanup")
    if cleanup is not None:
        unknown = cleanup.keys() - CLEANUP_DEFAULTS.keys()
        if unknown:
            raise ConfigError(
                f"{path}: unknown [cleanup] key(s) {', '.join(sorted(unknown))}. Known: {', '.join(CLEANUP_DEFAULTS)}."
            )
        cleanup = CLEANUP_DEFAULTS | cleanup
        if not 0 < cleanup["pause_to"] < cleanup["max_pause"]:
            raise ConfigError(f"{path}: [cleanup] needs 0 < pause_to < max_pause.")
        cleanup["keep"] = [time(t, "[cleanup] keep") for t in cleanup["keep"]]

    return Config(
        path=path.resolve(),
        name=path.stem,
        raw=ROOT / "raw" / f"{path.stem}-raw",
        language=language,
        timeline=Timeline(segments),
        masks=cfg.get("masks", []),
        banners=cfg.get("banners", []),
        banner_font=cfg.get("banner_font", "Fira Sans"),
        chapters=[
            (time(t, "chapter start"), title) for t, title in cfg.get("chapters", [])
        ],
        subtitle_fixes=fixes,
        subtitle_edits={
            time(t, "subtitle edit"): text for t, text in cfg.get("subtitle_edits", [])
        },
        transcribe=cfg.get("transcribe", {}),
        survey=cfg.get("survey", {}),
        cleanup=cleanup,
    )


# Subtitles and chapters ------------------------------------------------------


def read_srt(path: Path, fixes):
    for block in path.read_text(encoding="utf-8").strip().split("\n\n"):
        lines = block.strip().splitlines()
        if len(lines) < 3:
            continue
        start, end = (seconds(x.strip()) for x in lines[1].split("-->"))
        text = "\n".join(line.strip() for line in lines[2:])
        for pattern, repl in fixes:
            text = pattern.sub(repl, text)
        yield start, end, text


# Subtitle tracks use a millisecond timescale (-time_base:s 1/1000): with ffmpeg's default,
# the QuickTime chapter track overflows and players such as QuickTime show no chapters.
MIN_CUE = 0.6  # seconds; shorter leftovers at a cut mostly show words that were cut


def edited_cues(cfg: Config):
    """Raw cues with fixes and edits applied, mapped onto the edited timeline."""
    tl = cfg.timeline
    raw = list(read_srt(Path(f"{cfg.raw}.srt"), cfg.subtitle_fixes))
    edits = dict(cfg.subtitle_edits)
    for i, (rs, re_, _) in enumerate(raw):
        match = next((t for t in edits if abs(t - rs) < 0.05), None)
        if match is not None:
            raw[i] = (rs, re_, edits.pop(match))
    if edits:
        raise ConfigError(
            f"{cfg.path}: no cue starts at {', '.join(stamp(t) for t in edits)} (subtitle_edits). "
            f"Use the cue start time from {cfg.raw.name}.srt."
        )
    if cfg.cleaned and cfg.cleanup["fillers"]:
        raw = [(rs, re_, strip_fillers(text, cfg.language)) for rs, re_, text in raw]
    cues = [
        (es, ee, text)
        for rs, re_, text in raw
        if text
        for s, e, _ in tl.raw_clip(rs, re_)
        if e - s >= MIN_CUE
        or e - s >= re_ - rs - 1e-6  # whole cues stay, however short
        for es, ee in [edited_span(cfg, s, e)]
        if ee > es
    ]
    cues.sort()
    # MP4 subtitle tracks cannot show overlapping cues, so notes join the speech cues they overlap.
    for b in cfg.banners:
        if "subtitle_from" not in b:
            continue
        note = f"[{b['title']}: {b['text']}]"
        for s, e, _ in tl.raw_clip(
            seconds(b["subtitle_from"]), seconds(b["subtitle_to"])
        ):
            ns, ne = edited_span(cfg, s, e)
            hits = [i for i, (s, e, _) in enumerate(cues) if s < ne and e > ns]
            for i in hits:
                s, e, text = cues[i]
                cues[i] = (s, e, f"{note}\n{text}")
            if not hits:
                cues.append((ns, ne, note))
    return sorted(cues)


def edited_span(cfg: Config, start: float, end: float) -> tuple[float, float]:
    """Edited times of a raw interval within one config segment. Cleanup cuts inside it
    shorten it rather than split it, so cues are not chopped up at every removed filler."""
    tl = cfg.edit
    es, ee = tl.edited(start), tl.edited(end)
    return (tl.duration if es is None else es), (tl.duration if ee is None else ee)


FILLER_WORDS = {"de": "ähm|äh|öhm|hm", "en": "um|uh|uhm|erm|hm"}


def strip_fillers(text: str, language: str) -> str:
    """Drop filler words that cleanup removed from the audio, with their punctuation."""
    filler = rf"(?i:\b(?:{FILLER_WORDS[language]})\b)[,.…]*[ \t]*"
    # a word that followed a filler at a sentence start begins the sentence now
    text2 = re.sub(
        rf"((?:^|[.?!])[ \t]*){filler}(\w)", lambda m: m[1] + m[2].upper(), text
    )
    out, n = re.subn(filler, "", text2)
    n += text2 != text
    if not n:
        return text
    out = re.sub(r",[ \t]*([.?!])", r"\1", out)
    lines = [
        re.sub(r"[ \t]+", " ", line).strip().lstrip(", ") for line in out.splitlines()
    ]
    out = "\n".join(line for line in lines if line)
    if out and text[:1].isupper():
        out = out[0].upper() + out[1:]
    return out


def write_subtitles(cues, srt: Path, vtt: Path) -> None:
    srt.write_text(
        "\n".join(
            f"{i}\n{stamp(s, ',')} --> {stamp(e, ',')}\n{text}\n"
            for i, (s, e, text) in enumerate(cues, 1)
        ),
        encoding="utf-8",
    )
    vtt.write_text(
        "WEBVTT\n\n"
        + "\n".join(f"{stamp(s)} --> {stamp(e)}\n{text}\n" for s, e, text in cues),
        encoding="utf-8",
    )


def edited_chapters(cfg: Config):
    tl = cfg.edit
    starts = [(tl.edited(t), title) for t, title in cfg.chapters]
    starts = [(t, title) for t, title in starts if t is not None]
    ends = [t for t, _ in starts[1:]] + [tl.duration]
    return [(s, e, title) for (s, title), e in zip(starts, ends) if e > s]


def write_chapters(chapters, ffmeta: Path, vtt: Path) -> None:
    def esc(x: str) -> str:
        for ch in "\\=;#\n":
            x = x.replace(ch, "\\" + ch)
        return x

    ffmeta.write_text(
        ";FFMETADATA1\n"
        + "".join(
            f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={round(s * 1000)}\nEND={round(e * 1000)}\ntitle={esc(t)}\n"
            for s, e, t in chapters
        ),
        encoding="utf-8",
    )
    vtt.write_text(
        "WEBVTT\n\n"
        + "\n".join(f"{stamp(s)} --> {stamp(e)}\n{t}\n" for s, e, t in chapters),
        encoding="utf-8",
    )


# Cleanup: fillers and pauses ---------------------------------------------------
#
# CrisperWhisper (crisper.py) marks fillers as [UM]/[UH], but its timestamps are only roughly right
# and fillers often run straight into the next word. A filler is a voiced stretch of steady pitch,
# so its exact extent comes from a pitch track around the timestamp, and cuts go to the quietest
# point next to it. Pauses are shortened only where the audio is silent and the screen does not
# change, so viewers never miss a click. All cuts land on the video frame grid, which keeps audio
# and video the same length in every kept stretch.

SR, HOP, WIN = (
    16000,
    160,
    640,
)  # audio rate for analysis, 10 ms frames, 40 ms analysis window
QUIET = -38  # dB; a filler cut point this quiet counts as clean
PITCH_JUMP = 0.12  # relative pitch change that ends a steady-pitch run
SILENCE = -38  # dB over 100 ms; quieter counts as pause
MOTION = (
    24  # largest per-pixel change between frames that still counts as a static screen
)


def is_filler(word: str) -> bool:
    return word.strip(".,") in ("[UM]", "[UH]")


def audio_levels(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """16 kHz mono samples and the level in dB of a 40 ms window every 10 ms."""
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True, check=True).stdout  # fmt: skip
    audio = np.frombuffer(pcm, np.int16)
    n = len(audio) // HOP
    power = np.empty(n)
    for i in range(
        0, n, 360_000
    ):  # an hour of 10 ms blocks at a time, to keep memory low
        block = audio[i * HOP : min(i + 360_000, n) * HOP].astype(np.float32) / 32768
        power[i : i + len(block) // HOP] = (block.reshape(-1, HOP) ** 2).mean(axis=1)
    window = np.convolve(power, np.ones(WIN // HOP) / (WIN // HOP), mode="full")[
        WIN // HOP - 1 : n
    ]
    return audio, 10 * np.log10(window + 1e-12)


def pitch(audio: np.ndarray, i: int) -> float:
    """F0 in Hz of the 40 ms window at frame i, 0 if unvoiced."""
    x = audio[i * HOP : i * HOP + WIN].astype(np.float32)
    x = x - x.mean()
    r = np.correlate(x, x, "full")[WIN - 1 :]
    if len(r) < SR // 70 or r[0] <= 0:
        return 0.0
    r = r / r[0]
    k = SR // 300 + int(np.argmax(r[SR // 300 : SR // 70]))
    return SR / k if r[k] > 0.5 else 0.0


def filler_cuts(
    words: list[dict], audio: np.ndarray, db: np.ndarray
) -> list[tuple[float, float, str]]:
    """(start, end, detail) per filler, from the steady-pitch run that overlaps its timestamps."""
    n = len(db)

    def t(i: int) -> float:  # frame -> seconds, at the window centre
        return i * HOP / SR + WIN / 2 / SR

    def fr(x: float) -> int:
        return min(max(round((x - WIN / 2 / SR) * SR / HOP), 0), n - 1)

    def quietest(a: float, b: float) -> tuple[float, float]:
        i, j = sorted((fr(a), fr(b)))
        k = i + int(np.argmin(db[i : j + 1]))
        return t(k), db[k]

    cuts = []
    for k, w in enumerate(words):
        if not is_filler(w["word"]):
            continue
        s0, e0 = w["start"], w["end"]
        lo, hi = fr(s0 - 0.6), fr(e0 + 0.6)
        f0 = [pitch(audio, i) if db[i] >= -40 else 0.0 for i in range(lo, hi)]
        runs, cur = [], None  # steady-pitch runs as [first, last] frame
        for i, f in enumerate(f0, start=lo):
            if f and cur and abs(f / f0[i - 1 - lo] - 1) < PITCH_JUMP:
                cur[1] = i
            else:
                if cur:
                    runs.append(cur)
                cur = [i, i] if f else None
        if cur:
            runs.append(cur)
        spoken = [  # neighbouring real words, which a filler cut must not take
            (v["start"], v["end"])
            for v in words[max(k - 3, 0) : k + 4]
            if not is_filler(v["word"])
        ]
        found = []  # (overlap with the filler's timestamps, clean, free, start, end)
        for r in runs:
            a, b = t(r[0]), t(r[1])
            if b - a < 0.1 or a > e0 + 0.3 or b < s0 - 0.3:
                continue
            prev = max((q[1] for q in runs if q[1] < r[0]), default=None)
            nxt = min((q[0] for q in runs if q[0] > r[1]), default=None)
            s, sdb = quietest(max(a - 0.3, t(prev) + 0.02 if prev else 0), a - 0.01)
            e, edb = quietest(
                b + 0.02, max(min(b + 0.3, t(nxt) - 0.01 if nxt else b + 0.3), b + 0.03)
            )
            free = all(min(e, y) - max(s, x) <= 0.05 for x, y in spoken)
            found.append(
                (min(b, e0) - max(a, s0), sdb < QUIET and edb < QUIET, free, s, e)
            )
        near = [f for f in found if f[0] > -0.15]
        if not near:
            continue  # no voiced filler found: leave it
        best = max(near, key=lambda f: f[0])  # the earlier run on a tie
        if not best[1]:
            # A run fused to its neighbour is often that word's drawn-out end ("contro-o-ol um"),
            # so a free-standing run close by is the better guess.
            free = [f for f in found if f[1] and f[2]]
            best = max(free, key=lambda f: f[0], default=best)
        _, clean, _, s, e = best
        kind = "clean" if clean else "join"
        cuts.append((s, e, f"{w['word']} {kind}"))
    return cuts


def screen_motion(cfg: Config, fps: float) -> np.ndarray:
    """Largest pixel change from the previous frame, per frame, with the Zoom panel blanked out.
    Cached in survey/, as it decodes the whole video (~12 min for 90 min)."""
    cache = cfg.dir / "survey" / f"{cfg.name}-motion.npy"
    if cache.exists():
        return np.load(cache)
    p = cfg.survey.get("panel", {"x": 2112, "y": 0, "w": 448, "h": 384})
    print(
        f"measuring screen motion in {cfg.raw.name}.mp4 (about 1/8 of real time)",
        file=sys.stderr,
    )
    with tempfile.TemporaryDirectory() as tmp:
        meta = Path(tmp) / "motion.txt"
        subprocess.run(["ffmpeg", "-v", "error", "-hwaccel", "auto", "-i", f"{cfg.raw}.mp4", "-an",
                        "-vf", (f"drawbox=x={p['x']}:y={p['y']}:w={p['w']}:h={p['h']}:color=black:t=fill,"
                                "scale=iw/2:-2,format=gray,tblend=all_mode=difference,signalstats,"
                               f"metadata=print:key=lavfi.signalstats.YMAX:file={meta}"),
                        "-f", "null", "-"], check=True)  # fmt: skip
        text = meta.read_text()
    times = [float(x) for x in re.findall(r"pts_time:([0-9.]+)", text)]
    ymax = [int(x) for x in re.findall(r"YMAX=([0-9]+)", text)]
    motion = np.zeros(round(max(times) * fps) + 1, np.uint8)
    motion[np.round(np.array(times) * fps).astype(int)] = ymax
    cache.parent.mkdir(exist_ok=True)
    np.save(cache, motion)
    return motion


def pause_cuts(
    db, words, fillers, motion, fps, max_pause, pause_to
) -> list[tuple[float, float, str]]:
    """Middle parts of pauses longer than max_pause, so that pause_to remains, where the screen is static."""
    power = 10 ** (db / 10)
    smooth = 10 * np.log10(np.convolve(power, np.ones(10) / 10, mode="same") + 1e-12)
    silent = smooth < SILENCE
    step = HOP / SR
    for s, e, _ in fillers:  # a removed filler inside a pause is part of the pause
        silent[int(s / step) : int(e / step) + 1] = True
    speech = [(w["start"], w["end"]) for w in words if not is_filler(w["word"])]
    edges = np.flatnonzero(np.diff(np.concatenate([[0], silent.astype(np.int8), [0]])))
    cuts = []
    for i, j in zip(edges[::2], edges[1::2]):
        ps, pe = i * step, j * step
        if pe - ps <= max_pause:
            continue
        lo, hi = ps + pause_to / 2, pe - pause_to / 2
        spans = [(lo, hi)]
        for ws, we in speech:  # CrisperWhisper heard a word here after all: keep it
            if ws < hi and we > lo:
                spans = [
                    x
                    for a, b in spans
                    for x in ((a, min(b, ws - 0.2)), (max(a, we + 0.2), b))
                    if x[1] > x[0]
                ]
        for a, b in spans:
            k0, k1 = math.ceil(a * fps), min(math.floor(b * fps), len(motion) - 1)
            if k1 <= k0:
                continue
            # still[k]: frame k0+1+k looks like the one before it
            still = np.concatenate(
                [[0], motion[k0 + 1 : k1 + 1] <= MOTION, [0]]
            ).astype(np.int8)
            runs = np.flatnonzero(np.diff(still))
            for r0, r1 in zip(
                runs[::2], runs[1::2]
            ):  # frames k0+r0 .. k0+r1 are identical
                if (r1 - r0) / fps >= 0.3:
                    cuts.append(
                        ((k0 + r0) / fps, (k0 + r1) / fps, f"pause {pe - ps:.1f}s")
                    )
    return cuts


def cleanup_path(cfg: Config) -> Path:
    return cfg.dir / "survey" / f"{cfg.name}-cleanup.tsv"


def cleanup_header(c: dict) -> str:
    return (
        f"# fillers={c['fillers']} max_pause={c['max_pause']} pause_to={c['pause_to']}"
    )


def load_cleanup(cfg: Config) -> None:
    """Apply survey/NAME-cleanup.tsv to the timeline, except cuts at a `keep` time."""
    path = cleanup_path(cfg)
    if not path.exists():
        raise ConfigError(
            f"{path.name} not found. Run `just cleanup {cfg.name}` first, or pass --no-cleanup."
        )
    lines = path.read_text(encoding="utf-8").splitlines()
    if lines[0] != cleanup_header(cfg.cleanup):
        raise ConfigError(
            f"{path.name} was made with other [cleanup] settings. Run `just cleanup {cfg.name}` again."
        )
    cuts = []
    for line in lines[1:]:
        a, b, *_ = line.split("\t")
        a, b = seconds(a), seconds(b)
        if not any(a - 0.05 <= k <= b + 0.05 for k in cfg.cleanup["keep"]):
            cuts.append((a, b))
    cfg.cleaned = cfg.timeline.without(sorted(cuts))


def cmd_cleanup(cfg: Config, args) -> int:
    """Find filler and pause cuts and write them to survey/NAME-cleanup.tsv (raw times)."""
    if cfg.cleanup is None:
        print(
            f"{cfg.path.name} has no [cleanup] table, so there is nothing to do.",
            file=sys.stderr,
        )
        return 1
    words_json = Path(f"{cfg.raw}.words.json")
    if not words_json.exists():
        print(
            f"{words_json.name} not found. Run `just words {cfg.name}` first.",
            file=sys.stderr,
        )
        return 1
    words = json.loads(words_json.read_text(encoding="utf-8"))
    rate = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=r_frame_rate",
                           "-of", "csv=p=0", f"{cfg.raw}.mp4"], capture_output=True, text=True, check=True).stdout  # fmt: skip
    num, den = rate.strip().split("/")
    fps = int(num) / int(den)
    if args.dry_run:
        print(
            f"would analyse {len(words)} words at {fps:g} fps into {cleanup_path(cfg)}"
        )
        return 0
    c = cfg.cleanup
    audio, db = audio_levels(
        Path(f"{cfg.raw}.m4a")
        if Path(f"{cfg.raw}.m4a").exists()
        else Path(f"{cfg.raw}.mp4")
    )
    fillers = filler_cuts(words, audio, db) if c["fillers"] else []
    motion = screen_motion(cfg, fps)
    pauses = pause_cuts(db, words, fillers, motion, fps, c["max_pause"], c["pause_to"])
    cuts = []
    for s, e, what in sorted(fillers + pauses):
        # frame grid: shrink inward, so a cut never takes more than the analysis found
        s, e = math.ceil(s * fps - 1e-6) / fps, math.floor(e * fps + 1e-6) / fps
        if e - s < 0.08:
            continue
        if cuts and s <= cuts[-1][1]:
            cuts[-1] = (cuts[-1][0], max(e, cuts[-1][1]), f"{cuts[-1][2]} + {what}")
        else:
            cuts.append((s, e, what))
    path = cleanup_path(cfg)
    path.write_text(
        cleanup_header(c)
        + "\n"
        + "".join(f"{stamp(s)}\t{stamp(e)}\t{what}\n" for s, e, what in cuts),
        encoding="utf-8",
    )
    found = sum(is_filler(w["word"]) for w in words)
    print(f"{len(fillers)} of {found} fillers ({sum(e - s for s, e, _ in fillers):.0f} s), "
          f"{len(pauses)} pause cuts ({sum(e - s for s, e, _ in pauses):.0f} s) -> {path}", file=sys.stderr)  # fmt: skip
    longest = sorted(pauses, key=lambda x: x[0] - x[1])[:5]
    for s, e, what in sorted(longest):
        print(
            f"  longest pause cuts: {stamp(s)} removes {e - s:.1f} s ({what})",
            file=sys.stderr,
        )
    return 0


# Video -----------------------------------------------------------------------


@functools.cache  # one lookup and one warning per font, not per banner
def banner_font(family: str, style: str, size: int) -> ImageFont.FreeTypeFont:
    """Installed font by name, through fontconfig, as Pillow only takes file paths.
    Warns and substitutes if `family` is not installed, so a missing font never stops an encode."""
    if not shutil.which("fc-match"):
        print(
            "warning: fc-match (fontconfig) not found, banners use Pillow's default font.",
            file=sys.stderr,
        )
        return ImageFont.load_default(size)
    found = subprocess.run(
        ["fc-match", "-f", "%{family}\n%{file}", f"{family}:style={style}"],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    names, _, file = found.partition("\n")
    if family not in names.split(","):
        print(
            f"warning: font '{family} {style}' not installed, banners use {Path(file).name} instead. "
            "Install it or set banner_font in the config.",
            file=sys.stderr,
        )
    return ImageFont.truetype(file, size)


def render_banner(title: str, text: str, path: Path, font: str) -> None:
    """Slide-style callout: tinted box, accent bar on the left, bold title above the text."""
    bold = banner_font(font, "SemiBold", 54)
    body = banner_font(font, "Regular", 54)
    pad, bar, gap = 36, 14, 10
    tw = max(bold.getlength(title), body.getlength(text))
    th = bold.size + gap + body.size
    w, h = int(bar + 2 * pad + tw), int(2 * pad + th + 12)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, h], fill=BANNER_FILL)
    d.rectangle([0, 0, bar, h], fill=BANNER_ACCENT)
    d.text((bar + pad, pad), title, font=bold, fill=BANNER_TITLE)
    d.text((bar + pad, pad + bold.size + gap), text, font=body, fill=BANNER_TEXT)
    img.save(path)


def video_filter(
    cfg: Config, segments, heights: list[str], audio: int | None = None
) -> str:
    """Mask and annotate in raw time, keep `segments`, then scale to each of `heights`.
    `audio` is the input index of the matching `edited_audio`."""
    parts = []
    boxes = []
    for m in cfg.masks:
        box = (
            f"drawbox=x={m['x']}:y={m['y']}:w={m['w']}:h={m['h']}:color=0x1a1a1a:t=fill"
        )
        if "from" in m:
            box += f":enable='between(t,{seconds(m['from'])},{seconds(m['to'])})'"
        boxes.append(box)
    parts.append(f"[0:v]{','.join(boxes) or 'null'}[masked]")
    prev = "masked"
    for i, b in enumerate(cfg.banners, start=1):
        parts.append(
            f"[{prev}][{i}:v]overlay=x={b['x']}:y={b['y']}"
            f":enable='between(t,{seconds(b['from'])},{seconds(b['to'])})'[ann{i}]"
        )
        prev = f"ann{i}"
    n = len(segments)
    parts.append(f"[{prev}]split={n}" + "".join(f"[vs{i}]" for i in range(n)))
    for i, (a, b) in enumerate(segments):
        parts.append(f"[vs{i}]trim=start={a}:end={b},setpts=PTS-STARTPTS[v{i}]")
    parts.append("".join(f"[v{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[vcat]")
    parts.append(f"[vcat]split={len(heights)}" + "".join(f"[pre{h}]" for h in heights))
    if audio is not None:
        parts.append(
            f"[{audio}:a]asplit={len(heights)}" + "".join(f"[aud{h}]" for h in heights)
        )
    for h in heights:
        parts.append(f"[pre{h}]scale=-2:{h}:flags=lanczos[vid{h}]")
    return ";\n".join(parts)


def edited_audio(cfg: Config, segments, wav: Path, dry_run: bool = False) -> list[str]:
    """Write the audio of `segments` to `wav` and return its ffmpeg input arguments.
    Cuts get an equal-power crossfade: a fade out and in would dip to silence, which sounds
    choppy where a cut lands in running speech. The length stays the sum of the segments."""
    if dry_run:
        return ["-i", str(wav)]
    sr, n = 48000, round(FADE * 48000)
    h = n // 2
    t0 = max(math.floor((segments[0][0] - FADE) * 1000) / 1000, 0)
    t1 = segments[-1][1] + FADE
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{t1 - t0:.3f}",
                          "-i", f"{cfg.raw}.mp4", "-vn", "-f", "s16le", "-ac", "2", "-ar", str(sr), "-"],
                         capture_output=True, check=True).stdout  # fmt: skip
    x = np.frombuffer(pcm, np.int16).reshape(-1, 2)
    base = round(t0 * sr)
    ramp = np.sin((np.arange(n) + 0.5) / n * np.pi / 2)[:, None].astype(np.float32)

    def take(
        i: int, j: int
    ) -> np.ndarray:  # samples i..j in raw time, zero outside the file
        out = np.zeros((j - i, 2), np.float32)
        a, b = max(i - base, 0), min(j - base, len(x))
        if b > a:
            out[a - (i - base) : b - (i - base)] = x[a:b]
        return out

    tail = None
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        last = len(segments) - 1
        for k, (a, b) in enumerate(segments):
            buf = take(
                round(a * sr) - (h if k else 0), round(b * sr) + (h if k < last else 0)
            )
            buf[:n] *= ramp
            buf[-n:] *= ramp[::-1]
            if tail is not None:
                buf[:n] += tail
            if k < last:
                buf, tail = buf[:-n], buf[-n:]
            w.writeframes(np.clip(buf, -32768, 32767).astype(np.int16).tobytes())
    return ["-i", str(wav)]


def poster_input(cfg: Config, dry_run: bool) -> list[str]:
    """Write NAME-poster.jpg next to the videos, for a web player's `poster`, and return it as
    an ffmpeg input. Empty without raw/NAME-poster.{png,jpg}."""
    if not cfg.poster:
        return []
    jpg = Path(f"{cfg.out}-poster.jpg")
    if not dry_run:
        img = Image.open(cfg.poster).convert("RGBA")
        img.thumbnail((1920, 1080), Image.Resampling.LANCZOS)
        flat = Image.new("RGB", img.size, "white")
        flat.paste(img, mask=img)
        flat.save(jpg, quality=90)
    return ["-i", str(jpg)]


def poster_output(index: int) -> list[str]:
    """Embed input `index` as cover art: the second video stream, marked as attached picture."""
    return ["-map", f"{index}:v", "-c:v:1", "copy", "-disposition:v:1", "attached_pic"]


def video_inputs(cfg: Config, tmp: Path) -> list[str]:
    inputs = ["-i", f"{cfg.raw}.mp4"]
    for i, b in enumerate(cfg.banners, start=1):
        png = tmp / f"banner{i}.png"
        render_banner(b["title"], b["text"], png, cfg.banner_font)
        inputs += ["-i", str(png)]
    return inputs


def seek(inputs: list[str], t: float) -> list[str]:
    """Fast-seek the raw video. -copyts keeps filter time equal to raw-recording time."""
    return ["-copyts", "-ss", f"{max(t, 0):.3f}", *inputs]


# Commands --------------------------------------------------------------------


def cmd_transcribe(cfg: Config, args) -> int:
    srt = Path(f"{cfg.raw}.srt")
    if srt.exists() and not args.force:
        print(f"{srt.name} exists. Rerun with --force to replace it.", file=sys.stderr)
        return 1
    if not args.dry_run and not shutil.which("whisper-cli"):
        print(
            "whisper-cli not found. See https://github.com/ggml-org/whisper.cpp#quick-start",
            file=sys.stderr,
        )
        return 1
    audio = next(
        (
            Path(f"{cfg.raw}{ext}")
            for ext in (".m4a", ".mp4")
            if Path(f"{cfg.raw}{ext}").exists()
        ),
        None,
    )
    model = Path(
        cfg.transcribe.get("model", WHISPER_MODELS / "ggml-large-v3-turbo.bin")
    ).expanduser()
    vad = Path(
        cfg.transcribe.get("vad_model", WHISPER_MODELS / "ggml-silero-v5.1.2.bin")
    ).expanduser()
    for p, what in [
        (audio, f"{cfg.raw.name}.m4a or .mp4"),
        (model, "Whisper model"),
        (vad, "VAD model"),
    ]:
        if p is None or not p.exists():
            print(f"{what} not found{f' at {p}' if p else ''}.", file=sys.stderr)
            return 1
    print(
        f"transcribing {audio.name} ({cfg.language}) with {model.name} into {srt.name}",
        file=sys.stderr,
    )
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio16k.wav"
        steps = [
            ["ffmpeg", "-v", "error", "-y", "-i", str(audio), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)],
            ["whisper-cli", "-m", str(model), "--vad", "-vm", str(vad), "-l", cfg.language, "-t", str(min(8, os.cpu_count() or 4)),
             "-ml", "84", "-sow", "--prompt", cfg.transcribe.get("prompt", ""),
             "-osrt", "-of", str(cfg.raw), str(wav)],
        ]  # fmt: skip
        for step in steps:
            if rc := run(step, args.dry_run):
                return rc
    return 0


def cmd_survey(cfg: Config, args) -> int:
    """Slide titles to stdout as TSV (raw time, title); Zoom panel mosaic to ./survey/."""
    if not shutil.which("tesseract"):
        print(
            "tesseract not found. See https://tesseract-ocr.github.io/tessdoc/Installation.html",
            file=sys.stderr,
        )
        return 1
    out = cfg.dir / "survey"
    out.mkdir(exist_ok=True)
    video = f"{cfg.raw}.mp4"
    panel = cfg.survey.get("panel", {"x": 2112, "y": 0, "w": 448, "h": 384})
    slides = cfg.survey.get("slides", {"x": 0, "y": 60, "w": 2000, "h": 700})
    print(
        f"surveying {Path(video).name}: slide changes (takes a few minutes), then the Zoom panel",
        file=sys.stderr,
    )

    times = keyframe_times(video)
    mosaic = out / f"{cfg.name}-panel-%02d.png"
    run(["ffmpeg", "-v", "error", "-y", "-skip_frame", "nokey", "-i", video, "-fps_mode", "passthrough",
         "-vf", f"crop={panel['w']}:{panel['h']}:{panel['x']}:{panel['y']},scale=112:-2,pad=iw+2:ih+2:1:1:red,tile=16x8",
         str(mosaic)], args.dry_run)  # fmt: skip
    (out / f"{cfg.name}-panel-times.txt").write_text(
        "".join(
            f"{i // 128 + 1:02}\t{i % 128}\t{stamp(t)}\n" for i, t in enumerate(times)
        ),
        encoding="utf-8",
    )
    print(f"panel mosaics: {out}/{cfg.name}-panel-NN.png (16x8 tiles each, one per keyframe;"
          f" mosaic/tile/time in {cfg.name}-panel-times.txt)", file=sys.stderr)  # fmt: skip

    with tempfile.TemporaryDirectory() as tmp:
        meta = Path(tmp) / "meta.txt"
        crop = f"crop={slides['w']}:{slides['h']}:{slides['x']}:{slides['y']}"
        rc = run(["ffmpeg", "-v", "error", "-y", "-i", video,
                  "-vf", f"fps=2,{crop},select='gt(scene,0.1)',metadata=print:file={meta}",
                  "-fps_mode", "vfr", f"{tmp}/%05d.png"], args.dry_run)  # fmt: skip
        if rc or args.dry_run:
            return rc
        pts = [float(x) for x in re.findall(r"pts_time:([0-9.]+)", meta.read_text())]
        last = None
        print("raw_time\ttitle")
        for t, png in zip(pts, sorted(Path(tmp).glob("*.png"))):
            ocr = subprocess.run(["tesseract", str(png), "-", "-l", LANGUAGES[cfg.language][1]],
                                 capture_output=True, text=True, check=False).stdout  # fmt: skip
            title = next(
                (line.strip() for line in ocr.splitlines() if len(line.strip()) > 3), ""
            )
            if title and title != last:
                print(f"{stamp(t)}\t{title}", flush=True)
                last = title
    return 0


def keyframe_times(video: str) -> list[float]:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-skip_frame", "nokey", "-select_streams", "v",
         "-show_entries", "frame=pts_time", "-of", "csv=p=0", video],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return [float(x) for x in probe.stdout.split()]


def cmd_preview(cfg: Config, args) -> int:
    """Clips of 6 s on either side of every cut, plus one still per banner."""
    out = cfg.dir / "preview"
    out.mkdir(exist_ok=True)
    segs = cfg.timeline.segments
    rc = 0
    with tempfile.TemporaryDirectory() as tmp:
        inputs = video_inputs(cfg, Path(tmp))
        for i, ((_, end), (start, _)) in enumerate(itertools.pairwise(segs), start=1):
            around = [(end - 6, end), (start, start + 6)]
            wav = edited_audio(cfg, around, Path(tmp) / "audio.wav", args.dry_run)
            rc |= run(["ffmpeg", "-hide_banner", "-v", "error", "-y", *seek(inputs, end - 40), *wav,
                       "-filter_complex", video_filter(cfg, around, ["720"], len(cfg.banners) + 1),
                       "-map", "[vid720]", "-map", "[aud720]", "-c:v", "libx264", "-preset", "veryfast",
                       "-c:a", "aac", str(out / f"{cfg.label}-cut{i}.mp4")], args.dry_run)  # fmt: skip
        for i, b in enumerate(cfg.banners, start=1):
            at = seconds(b["to"]) - 1
            rc |= run(["ffmpeg", "-hide_banner", "-v", "error", "-y", *seek(inputs, at - 40),
                       "-filter_complex", video_filter(cfg, [(at, at + 0.5)], ["1080"]),
                       "-map", "[vid1080]", "-frames:v", "1", str(out / f"{cfg.label}-banner{i}.png")],
                      args.dry_run)  # fmt: skip
        if args.excerpt:
            a, b = (seconds(x) for x in args.excerpt.split(","))
            segs = [(s, e) for s, e, _ in cfg.edit.raw_clip(a, b)]
            cues = [(s - cfg.edit.edited(a), e - cfg.edit.edited(a), text) for s, e, text in edited_cues(cfg)
                    if cfg.edit.edited(a) <= s < (cfg.edit.edited(b) or cfg.edit.duration)]  # fmt: skip
            srt = Path(tmp) / "excerpt.srt"
            write_subtitles(cues, srt, srt.with_suffix(".vtt"))
            wav = edited_audio(cfg, segs, Path(tmp) / "audio.wav", args.dry_run)
            rc |= run(["ffmpeg", "-hide_banner", "-v", "error", "-y", *seek(inputs, a - 40), "-i", str(srt), *wav,
                       "-filter_complex", video_filter(cfg, segs, ["720"], len(cfg.banners) + 2),
                       "-map", "[vid720]", "-map", "[aud720]", "-map", f"{len(cfg.banners) + 1}:s",
                       "-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac", "-c:s", "mov_text",
                       str(out / f"{cfg.label}-excerpt.mp4")], args.dry_run)  # fmt: skip
    print(f"previews in {out}", file=sys.stderr)
    return rc


def cmd_encode(cfg: Config, args) -> int:
    (ROOT / "output").mkdir(exist_ok=True)
    for p in [Path(f"{cfg.raw}.mp4"), Path(f"{cfg.raw}.srt")]:
        if not p.exists():
            print(
                f"{p.name} not found. Run `transcribe` first for the .srt.",
                file=sys.stderr,
            )
            return 1
    cues = edited_cues(cfg)
    chapters = edited_chapters(cfg)
    srt = Path(f"{cfg.out}.srt")
    if not args.dry_run:
        write_subtitles(cues, srt, Path(f"{cfg.out}.vtt"))
    print(
        f"encoding {cfg.label}: {stamp(cfg.edit.duration)} from {len(cfg.edit.segments)} segments, "
        f"{len(cues)} subtitle cues, {len(chapters)} chapters, {len(cfg.banners)} banners",
        file=sys.stderr,
    )
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        chapters_vtt = (
            tmp / "chapters.vtt" if args.dry_run else Path(f"{cfg.out}-chapters.vtt")
        )
        write_chapters(chapters, tmp / "chapters.txt", chapters_vtt)
        inputs = video_inputs(cfg, tmp) + [
            "-i",
            str(srt),
            "-i",
            str(tmp / "chapters.txt"),
            *edited_audio(cfg, cfg.edit.segments, tmp / "audio.wav", args.dry_run),
            *poster_input(cfg, args.dry_run),
        ]
        sub_in, chap_in = len(cfg.banners) + 1, len(cfg.banners) + 2
        tag = LANGUAGES[cfg.language][0]
        heights = [h for h, _ in RENDITIONS]
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-y",
            *inputs,
            "-filter_complex",
            video_filter(cfg, cfg.edit.segments, heights, len(cfg.banners) + 3),
        ]
        for h, crf in RENDITIONS:
            cmd += [
                "-map", f"[vid{h}]", "-map", f"[aud{h}]", "-map", f"{sub_in}:s",
                "-map_chapters", str(chap_in),
                "-c:v:0", "libx264", "-preset", "slow", "-crf", crf, "-pix_fmt:v:0", "yuv420p",
                "-c:a", "aac", "-b:a", "128k", "-metadata:s:a:0", f"language={tag}",
                "-c:s", "mov_text", "-time_base:s", "1/1000", "-metadata:s:s:0", f"language={tag}",
                *(poster_output(len(cfg.banners) + 4) if cfg.poster else []),
                "-movflags", "+faststart", f"{cfg.out}-{h}p.mp4",
            ]  # fmt: skip
        return run(cmd, args.dry_run)


def cmd_subtitles(cfg: Config, args) -> int:
    """Rewrite NAME.srt/.vtt and replace the subtitle track, chapters and poster in the encoded
    videos, without re-encoding."""
    videos = [Path(f"{cfg.out}-{h}p.mp4") for h, _ in RENDITIONS]
    missing = [v.name for v in videos if not v.exists()]
    if missing:
        print(f"{', '.join(missing)} not found. Run `encode` first.", file=sys.stderr)
        return 1
    cues = edited_cues(cfg)
    srt = Path(f"{cfg.out}.srt")
    if not args.dry_run:
        write_subtitles(cues, srt, Path(f"{cfg.out}.vtt"))
    print(
        f"replacing subtitles in {len(videos)} videos with {len(cues)} cues",
        file=sys.stderr,
    )
    tag = LANGUAGES[cfg.language][0]
    chapters = Path(tempfile.mkdtemp()) / "chapters.txt"
    write_chapters(edited_chapters(cfg), chapters, chapters.with_suffix(".vtt"))
    poster = poster_input(cfg, args.dry_run)
    for video in videos:
        tmp = video.with_suffix(".tmp.mp4")
        rc = run(["ffmpeg", "-hide_banner", "-v", "error", "-y", "-i", str(video), "-i", str(srt), "-i", str(chapters),
                  *poster, "-map", "0:V", "-map", "0:a", "-map", "1:s", "-map_chapters", "2",
                  "-c:v", "copy", "-c:a", "copy", *(poster_output(3) if poster else []), "-metadata:s:a:0", f"language={tag}", "-c:s", "mov_text", "-time_base:s", "1/1000", "-metadata:s:s:0", f"language={tag}",
                  "-movflags", "+faststart", str(tmp)], args.dry_run)  # fmt: skip
        if rc:
            tmp.unlink(missing_ok=True)
            return rc
        if not args.dry_run:
            tmp.replace(video)
    return 0


def cmd_check(cfg: Config, args) -> int:
    """One line per check on stdout. Exit 1 if any check failed."""
    want_duration = cfg.edit.duration
    want_chapters = len(edited_chapters(cfg))
    tag = LANGUAGES[cfg.language][0]
    failed = 0

    def report(ok: bool, what: str, detail: str) -> None:
        nonlocal failed
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'}  {what}  {detail}")

    for h, _ in RENDITIONS:
        f = Path(f"{cfg.out}-{h}p.mp4")
        if not f.exists():
            report(False, f.name, "missing")
            continue
        probe = json.loads(subprocess.run(
            ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-show_chapters", "-of", "json", str(f)],
            capture_output=True, text=True, check=True).stdout)  # fmt: skip
        pics = [s for s in probe["streams"] if s["disposition"].get("attached_pic")]
        streams = {s["codec_type"]: s for s in probe["streams"] if s not in pics}
        duration = float(probe["format"]["duration"])
        report(
            abs(duration - want_duration) < 0.25,
            f.name,
            f"duration {stamp(duration)} (expected {stamp(want_duration)})",
        )
        report(
            streams.get("video", {}).get("height") == int(h),
            f.name,
            f"video height {streams.get('video', {}).get('height')}",
        )
        report("audio" in streams, f.name, "audio track")
        sub_lang = streams.get("subtitle", {}).get("tags", {}).get("language")
        report(
            sub_lang == tag,
            f.name,
            f"subtitle track, language {sub_lang} (expected {tag})",
        )
        report(
            len(probe["chapters"]) == want_chapters,
            f.name,
            f"{len(probe['chapters'])} chapters (expected {want_chapters})",
        )
        if cfg.poster:
            report(bool(pics), f.name, "poster" if pics else "poster missing")
    for suffix in [".srt", ".vtt", "-chapters.vtt"] + (
        ["-poster.jpg"] if cfg.poster else []
    ):
        f = Path(f"{cfg.out}{suffix}")
        report(
            f.exists() and f.stat().st_size > 0,
            f.name,
            "present" if f.exists() else "missing",
        )
    return 1 if failed else 0


def run(cmd: list[str], dry_run: bool) -> int:
    if dry_run:
        print(
            " ".join(f"'{c}'" if any(ch in c for ch in " ;[]'\n") else c for c in cmd)
        )
        return 0
    return subprocess.run(cmd, check=False).returncode


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")
    commands = {
        "transcribe": (cmd_transcribe, "Whisper transcript of the raw audio"),
        "survey": (
            cmd_survey,
            "slide titles and Zoom panel mosaic, to fill in chapters and masks",
        ),
        "cleanup": (
            cmd_cleanup,
            "find filler and pause cuts (needs crisper.py's words.json)",
        ),
        "preview": (cmd_preview, "short clips around each cut and banner stills"),
        "encode": (cmd_encode, "final videos, subtitles and chapters"),
        "subtitles": (
            cmd_subtitles,
            "redo subtitles in encoded videos after fixing them, without re-encoding",
        ),
        "check": (cmd_check, "verify encoded files against the config"),
    }
    for name, (_, help_) in commands.items():
        sp = sub.add_parser(name, help=help_)
        sp.add_argument(
            "config",
            type=resolve_config,
            help="recording NAME (edits/NAME.toml) or path to a config",
        )
        if name != "check":
            sp.add_argument(
                "--dry-run",
                action="store_true",
                help="print the commands instead of running them",
            )
        if name == "transcribe":
            sp.add_argument(
                "--force", action="store_true", help="replace an existing RAW.srt"
            )
        if name == "preview":
            sp.add_argument(
                "--excerpt",
                metavar="FROM,TO",
                help="also render this raw stretch as edited, e.g. 00:05:00,00:10:00, to hear the cleanup",
            )
        if name in ("preview", "encode", "subtitles", "check"):
            sp.add_argument(
                "--no-cleanup",
                action="store_true",
                help="ignore [cleanup]: keep fillers and pauses (use with --variant)",
            )
            sp.add_argument(
                "--variant",
                default="",
                metavar="SUFFIX",
                help="name outputs NAME-SUFFIX* instead of NAME*, e.g. for experimental edits",
            )
    args = p.parse_args()
    variant = getattr(args, "variant", "")
    if variant and not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", variant):
        print(
            f"Variant '{variant}' must be lowercase letters, digits and dashes, e.g. nofillers.",
            file=sys.stderr,
        )
        return 2
    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        print(e, file=sys.stderr)
        return 2
    cfg.variant = variant
    if getattr(args, "no_cleanup", False):
        cfg.cleanup = None
    try:
        if cfg.cleanup is not None and args.command != "cleanup":
            load_cleanup(cfg)
        return commands[args.command][0](cfg, args)
    except ConfigError as e:
        print(e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
