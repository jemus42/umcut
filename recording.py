#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow>=11"]
# ///
"""Turn a raw Zoom workshop recording into trimmed, masked, subtitled and chaptered videos.

Every step reads one edit config, edits/NAME.toml, given as NAME or as a path.
All times in it are raw-recording positions. Inputs come from raw/NAME-raw.{mp4,m4a,srt},
results go to output/, and working files to preview/ and survey/.

  transcribe  Whisper transcript of the raw audio (RAW.srt). Run once per recording.
  survey      Slide titles at each slide change (for chapters) and a mosaic of the Zoom panel (for masks).
  preview     Short clips around each cut and a still per banner, in ./preview/.
  encode      output/NAME-1080p.mp4 and -720p.mp4, plus NAME.srt, NAME.vtt, NAME-chapters.vtt.
  subtitles   After changing subtitle fixes or edits: rewrite the subtitles in place, without re-encoding.
  check       Verify the encoded files against the config.
"""

import argparse
import itertools
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
FONTS = Path.home() / "Library/Fonts"
WHISPER_MODELS = Path.home() / ".cache/whisper-cpp"
BIPS_ORANGE = (250, 133, 55)
BIPS_TEXT_GRAY = (66, 66, 66)
FADE = 0.02  # seconds of audio fade at each cut, against clicks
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
        for a, b, off in self.offsets():
            s, e = max(start, a), min(end, b)
            if e > s:
                yield off + s - a, off + e - a


@dataclass
class Config:
    path: Path
    name: str
    raw: Path  # basename of RAW.mp4 / RAW.m4a / RAW.srt
    language: str
    timeline: Timeline
    masks: list[dict]
    banners: list[dict]
    chapters: list[tuple[float, str]]
    subtitle_fixes: list[tuple[re.Pattern, str]]
    subtitle_edits: dict[float, str] = field(default_factory=dict)
    transcribe: dict = field(default_factory=dict)
    survey: dict = field(default_factory=dict)
    variant: str = (
        ""  # suffix that keeps experimental output apart from the known-good files
    )

    @property
    def dir(self) -> Path:
        return ROOT

    @property
    def label(self) -> str:
        return f"{self.name}-{self.variant}" if self.variant else self.name

    @property
    def out(self) -> Path:
        return ROOT / "output" / self.label


KNOWN_KEYS = {
    "subtitle_edits",
    "language",
    "segments",
    "masks",
    "banners",
    "chapters",
    "subtitle_fixes",
    "transcribe",
    "survey",
}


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

    return Config(
        path=path.resolve(),
        name=path.stem,
        raw=ROOT / "raw" / f"{path.stem}-raw",
        language=language,
        timeline=Timeline(segments),
        masks=cfg.get("masks", []),
        banners=cfg.get("banners", []),
        chapters=[
            (time(t, "chapter start"), title) for t, title in cfg.get("chapters", [])
        ],
        subtitle_fixes=fixes,
        subtitle_edits={
            time(t, "subtitle edit"): text for t, text in cfg.get("subtitle_edits", [])
        },
        transcribe=cfg.get("transcribe", {}),
        survey=cfg.get("survey", {}),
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
    cues = [
        (s, e, text)
        for rs, re_, text in raw
        if text
        for s, e in tl.clip(rs, re_)
        if e - s >= MIN_CUE
        or e - s >= re_ - rs - 1e-6  # whole cues stay, however short
    ]
    cues.sort()
    # MP4 subtitle tracks cannot show overlapping cues, so notes join the speech cues they overlap.
    for b in cfg.banners:
        if "subtitle_from" not in b:
            continue
        note = f"[{b['title']}: {b['text']}]"
        for ns, ne in tl.clip(seconds(b["subtitle_from"]), seconds(b["subtitle_to"])):
            hits = [i for i, (s, e, _) in enumerate(cues) if s < ne and e > ns]
            for i in hits:
                s, e, text = cues[i]
                cues[i] = (s, e, f"{note}\n{text}")
            if not hits:
                cues.append((ns, ne, note))
    return sorted(cues)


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
    tl = cfg.timeline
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


# Video -----------------------------------------------------------------------


def render_banner(title: str, text: str, path: Path) -> None:
    """Slide-style callout: tinted box, accent bar on the left, bold title above the text."""
    bold = ImageFont.truetype(str(FONTS / "FiraSans-SemiBold.otf"), 54)
    body = ImageFont.truetype(str(FONTS / "FiraSans-Regular.otf"), 54)
    pad, bar, gap = 36, 14, 10
    tw = max(bold.getlength(title), body.getlength(text))
    th = bold.size + gap + body.size
    w, h = int(bar + 2 * pad + tw), int(2 * pad + th + 12)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, h], fill=(254, 240, 230, 245))
    d.rectangle([0, 0, bar, h], fill=BIPS_ORANGE)
    d.text((bar + pad, pad), title, font=bold, fill=(196, 92, 20))
    d.text((bar + pad, pad + bold.size + gap), text, font=body, fill=BIPS_TEXT_GRAY)
    img.save(path)


def video_filter(cfg: Config, segments, heights: list[str], audio: bool = True) -> str:
    """Mask and annotate in raw time, keep `segments`, then scale to each of `heights`."""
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
    if audio:
        parts.append(f"[0:a]asplit={n}" + "".join(f"[as{i}]" for i in range(n)))
    joined = ""
    for i, (a, b) in enumerate(segments):
        parts.append(f"[vs{i}]trim=start={a}:end={b},setpts=PTS-STARTPTS[v{i}]")
        if audio:
            parts.append(
                f"[as{i}]atrim=start={a}:end={b},asetpts=PTS-STARTPTS,"
                f"afade=t=in:d={FADE},afade=t=out:st={b - a - FADE:.3f}:d={FADE}[a{i}]"
            )
        joined += f"[v{i}][a{i}]" if audio else f"[v{i}]"
    parts.append(
        f"{joined}concat=n={n}:v=1:a={int(audio)}[vcat]" + ("[acat]" if audio else "")
    )
    parts.append(f"[vcat]split={len(heights)}" + "".join(f"[pre{h}]" for h in heights))
    if audio:
        parts.append(
            f"[acat]asplit={len(heights)}" + "".join(f"[aud{h}]" for h in heights)
        )
    for h in heights:
        parts.append(f"[pre{h}]scale=-2:{h}:flags=lanczos[vid{h}]")
    return ";\n".join(parts)


def video_inputs(cfg: Config, tmp: Path) -> list[str]:
    inputs = ["-i", f"{cfg.raw}.mp4"]
    for i, b in enumerate(cfg.banners, start=1):
        png = tmp / f"banner{i}.png"
        render_banner(b["title"], b["text"], png)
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
            ["whisper-cli", "-m", str(model), "--vad", "-vm", str(vad), "-l", cfg.language, "-t", "8",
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
            "tesseract not found. Install it with `brew install tesseract tesseract-lang`.",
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
            rc |= run(["ffmpeg", "-hide_banner", "-v", "error", "-y", *seek(inputs, end - 40),
                       "-filter_complex", video_filter(cfg, around, ["720"]),
                       "-map", "[vid720]", "-map", "[aud720]", "-c:v", "libx264", "-preset", "veryfast",
                       "-c:a", "aac", str(out / f"{cfg.label}-cut{i}.mp4")], args.dry_run)  # fmt: skip
        for i, b in enumerate(cfg.banners, start=1):
            at = seconds(b["to"]) - 1
            rc |= run(["ffmpeg", "-hide_banner", "-v", "error", "-y", *seek(inputs, at - 40),
                       "-filter_complex", video_filter(cfg, [(at, at + 0.5)], ["1080"], audio=False),
                       "-map", "[vid1080]", "-frames:v", "1", str(out / f"{cfg.label}-banner{i}.png")],
                      args.dry_run)  # fmt: skip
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
        f"encoding {cfg.label}: {stamp(cfg.timeline.duration)} from {len(cfg.timeline.segments)} segments, "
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
            video_filter(cfg, cfg.timeline.segments, heights),
        ]
        for h, crf in RENDITIONS:
            cmd += [
                "-map", f"[vid{h}]", "-map", f"[aud{h}]", "-map", f"{sub_in}:s",
                "-map_chapters", str(chap_in),
                "-c:v", "libx264", "-preset", "slow", "-crf", crf, "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k", "-metadata:s:a:0", f"language={tag}",
                "-c:s", "mov_text", "-time_base:s", "1/1000", "-metadata:s:s:0", f"language={tag}",
                "-movflags", "+faststart", f"{cfg.out}-{h}p.mp4",
            ]  # fmt: skip
        return run(cmd, args.dry_run)


def cmd_subtitles(cfg: Config, args) -> int:
    """Rewrite NAME.srt/.vtt and replace the subtitle track in the encoded videos, without re-encoding."""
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
    for video in videos:
        tmp = video.with_suffix(".tmp.mp4")
        rc = run(["ffmpeg", "-hide_banner", "-v", "error", "-y", "-i", str(video), "-i", str(srt), "-i", str(chapters),
                  "-map", "0:v", "-map", "0:a", "-map", "1:s", "-map_chapters", "2",
                  "-c:v", "copy", "-c:a", "copy", "-metadata:s:a:0", f"language={tag}", "-c:s", "mov_text", "-time_base:s", "1/1000", "-metadata:s:s:0", f"language={tag}",
                  "-movflags", "+faststart", str(tmp)], args.dry_run)  # fmt: skip
        if rc:
            tmp.unlink(missing_ok=True)
            return rc
        if not args.dry_run:
            tmp.replace(video)
    return 0


def cmd_check(cfg: Config, args) -> int:
    """One line per check on stdout. Exit 1 if any check failed."""
    want_duration = cfg.timeline.duration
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
        streams = {s["codec_type"]: s for s in probe["streams"]}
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
    for suffix in [".srt", ".vtt", "-chapters.vtt"]:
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
        if name in ("preview", "encode", "subtitles", "check"):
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
    try:
        return commands[args.command][0](cfg, args)
    except ConfigError as e:
        print(e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
