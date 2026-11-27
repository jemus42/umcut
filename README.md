# Screencast postprocessing

Pipeline that turns raw Zoom recordings of workshops into trimmed, masked, subtitled and chaptered videos.
One TOML file per recording holds every edit decision, and `recording.py` applies them with ffmpeg.

## Requirements

- [ffmpeg](https://ffmpeg.org/), [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/), e.g. `brew install ffmpeg uv just`
- [whisper.cpp](https://github.com/ggml-org/whisper.cpp) for transcription: `brew install whisper-cpp`, with the models `ggml-large-v3-turbo.bin` and `ggml-silero-v5.1.2.bin` in `~/.cache/whisper-cpp/` (download from the [whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp) and [whisper-vad](https://huggingface.co/ggml-org/whisper-vad) model repositories)
- [Tesseract](https://github.com/tesseract-ocr/tesseract) with German language data for `survey`: `brew install tesseract tesseract-lang`
- Fira Sans in `~/Library/Fonts/` for correction banners

## Layout

| Path | Contents | In git |
|---|---|---|
| `raw/NAME-raw.{mp4,m4a}` | Zoom export, renamed | no |
| `raw/NAME-raw.srt` | Whisper transcript, never edited by hand | yes |
| `edits/NAME.toml` | Edit decisions for one recording | yes |
| `output/` | Final videos, subtitles, chapters | no |
| `preview/`, `survey/` | Working files for checking cuts and finding chapters and masks | no |
| `templates/edit.toml` | Starting point for a new recording | yes |

`NAME` identifies a recording everywhere, e.g. `bipslab-training-t1-de`.

## Adding a recording

1. Copy the Zoom export to `raw/NAME-raw.mp4` and `raw/NAME-raw.m4a`.
2. `just new NAME`, then set `language` and the transcription `prompt` in `edits/NAME.toml`.
3. `just transcribe NAME` writes `raw/NAME-raw.srt` (about 6 minutes per 90 minutes of audio on an M1 Pro).
4. `just survey NAME` lists slide titles with their times in `survey/NAME-slides.tsv` and writes mosaics of the Zoom panel, one tile per keyframe, to `survey/`.
5. Fill in the config: kept `segments` (times from LosslessCut, without exporting there), `masks` for participant tiles, `chapters`, and `subtitle_fixes` for misheard terms.
6. `just preview NAME` renders 6 s either side of each cut and a still of each banner to `preview/`. Listen to each cut and adjust times until the joins sound clean.
7. `just all NAME` encodes and then checks the output.
8. Proofread the subtitles. Fix misheard words with `subtitle_fixes` (regexes) and whole cues with `subtitle_edits`, then `just subtitles NAME` swaps the subtitle track in the encoded videos in seconds, without re-encoding.

## Output

For each recording, `output/` gets:

- `NAME-1080p.mp4` and `NAME-720p.mp4`: H.264 and AAC, with a subtitle track and chapter markers
- `NAME.srt` and `NAME.vtt`: subtitles on the edited timeline, for web players
- `NAME-chapters.vtt`: chapters for web players

`just check NAME` verifies durations, resolutions, tracks and chapter counts, and exits non-zero on any mismatch.

Experimental edits get their own file names, so they never overwrite a known-good result: `just encode NAME --variant nofillers` writes `output/NAME-nofillers-1080p.mp4` and so on, and `just check NAME --variant nofillers` checks them.

## How it works

All times in a config refer to the raw recording.
`recording.py` applies masks and banners in raw time, then keeps only the listed segments and joins them with short audio fades.
Subtitles and chapters are mapped onto the edited timeline the same way, so changing a cut never shifts a banner, a mask or a chapter.
Frame-accurate cuts need a re-encode anyway, which is why LosslessCut is only used to find the times: Zoom writes a keyframe only every ~30 s.
