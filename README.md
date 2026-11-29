# Screencast postprocessing

Pipeline that turns raw Zoom recordings of workshops into trimmed, masked, subtitled and chaptered videos.
One TOML file per recording holds every edit decision, and `recording.py` applies them with ffmpeg.

## Requirements

Runs on macOS and Linux.
[uv](https://docs.astral.sh/uv/) installs the Python dependencies of `recording.py` and `crisper.py` on first run.
The rest has to be installed separately:

- [ffmpeg](https://ffmpeg.org/download.html) and [just](https://github.com/casey/just#installation)
- [whisper.cpp](https://github.com/ggml-org/whisper.cpp) for `transcribe`, which calls `whisper-cli` and expects the models `ggml-large-v3-turbo.bin` and `ggml-silero-v5.1.2.bin` in `~/.cache/whisper-cpp/` (from the [whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp) and [whisper-vad](https://huggingface.co/ggml-org/whisper-vad) model repositories). Other paths can be set with `model` and `vad_model` under `[transcribe]`.
- [Tesseract](https://tesseract-ocr.github.io/tessdoc/Installation.html) with language data for German (`deu`) or English (`eng`), for `survey`
- For correction banners: [fontconfig](https://www.freedesktop.org/wiki/Software/fontconfig/) (`fc-match`, usually installed along with ffmpeg) and [Fira Sans](https://github.com/bBoxType/FiraSans) in SemiBold and Regular, or another family set with `banner_font`. A missing font is replaced by a similar one, with a warning.

`just words` runs [CrisperWhisper](https://github.com/nyrahealth/CrisperWhisper) on a CUDA GPU or on Apple Silicon if there is one, and otherwise on the CPU, which is much slower.
`--device` picks one explicitly.
CrisperWhisper's weights are licensed for non-commercial research use only.

## Layout

| Path | Contents | In git |
|---|---|---|
| `raw/NAME-raw.{mp4,m4a}` | Zoom export, renamed | no |
| `raw/NAME-raw.srt` | Whisper transcript, never edited by hand | no |
| `raw/NAME-raw.words.json` | CrisperWhisper word timestamps, including fillers | no |
| `raw/NAME-poster.png` | Optional still shown before playback, e.g. the deck's title slide | no |
| `edits/NAME.toml` | Edit decisions for one recording | no |
| `output/` | Final videos, subtitles, chapters | no |
| `preview/`, `survey/` | Working files for checking cuts, finding chapters and masks, and the cleanup cuts | no |
| `templates/edit.toml` | Starting point for a new recording | yes |

`NAME` identifies a recording everywhere, e.g. `git-workshop-part1-de`.

## Adding a recording

1. Copy the Zoom export to `raw/NAME-raw.mp4` and `raw/NAME-raw.m4a`.
2. `just new NAME`, then set `language` and the transcription `prompt` in `edits/NAME.toml`.
3. `just transcribe NAME` writes `raw/NAME-raw.srt` (about 6 minutes per 90 minutes of audio on an M1 Pro).
4. `just words NAME` writes `raw/NAME-raw.words.json`, a verbatim transcript with fillers marked (about 45 minutes per 90 minutes of audio). It can run while you work on the next steps, and resumes if interrupted.
5. `just survey NAME` lists slide titles with their times in `survey/NAME-slides.tsv` and writes mosaics of the Zoom panel, one tile per keyframe, to `survey/`.
6. Fill in the config: kept `segments` (times from any player that shows the position, e.g. VLC), `masks` for participant tiles, `chapters`, and `subtitle_fixes` for misheard terms.
7. `just cleanup NAME` finds fillers and long pauses and writes the cuts to `survey/NAME-cleanup.tsv`.
8. `just preview NAME` renders 6 s either side of each cut and a still of each banner to `preview/`. Listen to each cut and adjust times until the joins sound clean. `--excerpt 00:05:00,00:10:00` also renders that stretch fully edited, to hear the cleanup.
9. `just all NAME` encodes and then checks the output.
10. Proofread the subtitles. Fix misheard words with `subtitle_fixes` (regexes) and whole cues with `subtitle_edits`, then `just subtitles NAME` swaps the subtitle track in the encoded videos in seconds, without re-encoding. It also attaches a poster added after the encode.

## Output

For each recording, `output/` gets:

- `NAME-1080p.mp4` and `NAME-720p.mp4`: H.264 and AAC, with a subtitle track and chapter markers
- `NAME.srt` and `NAME.vtt`: subtitles on the edited timeline, for web players
- `NAME-chapters.vtt`: chapters for web players
- `NAME-poster.jpg`, if `raw/NAME-poster.png` exists: for a web player's `poster` attribute. The same image is embedded in the MP4s as cover art, which Finder and most players show instead of the first frame.

`just check NAME` verifies durations, resolutions, tracks and chapter counts, and exits non-zero on any mismatch.

Experimental edits get their own file names, so they never overwrite a known-good result: `just encode NAME --variant test` writes `output/NAME-test-1080p.mp4` and so on, and `just check NAME --variant test` checks them.
For a version with fillers and pauses as spoken, use `--variant light --no-cleanup` on encode, subtitles and check.

## How it works

All times in a config refer to the raw recording.
`recording.py` applies masks and banners in raw time, then keeps only the listed segments and joins them with 20 ms audio crossfades, which avoid both clicks and the dip a fade out and in would leave in running speech.
Subtitles and chapters are mapped onto the edited timeline the same way, so changing a cut never shifts a banner, a mask or a chapter.
With `[cleanup]`, the cuts in `survey/NAME-cleanup.tsv` are taken out of the kept segments as well.
Fillers come from CrisperWhisper, which marks them but places them only roughly, so the exact extent of each filler comes from a pitch track (a filler is a stretch of steady pitch), and the cut goes to the quietest point next to it.
A pause longer than `max_pause` is shortened to `pause_to`, but only where the screen, minus the Zoom panel, does not change, so viewers never miss a click.
All cleanup cuts land on the video frame grid, which keeps audio and video in sync across hundreds of cuts.
Subtitle cues are shortened rather than split at these cuts, and filler words are removed from their text.
Zoom writes a keyframe only every ~30 s, so frame-accurate cuts need a re-encode.

## License

MIT, see `LICENSE`.
This covers the code in this repository only. The CrisperWhisper weights that `crisper.py` downloads have their own non-commercial license.
