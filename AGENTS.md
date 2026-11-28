# Agent notes

Read `README.md` first for the layout and the workflow.

## Rules

- Never commit media. `raw/` holds the only copy of each recording, so never delete, overwrite or re-encode files there.
- `raw/NAME-raw.srt` is Whisper output. Fix misheard words through `subtitle_fixes` and whole cues through `subtitle_edits` in the config, not by editing the file. Apply them to finished videos with `just subtitles NAME`, not a re-encode.
- All times in `edits/*.toml` are raw-recording positions, also after cuts. Do not convert them to edited time.
- Encoding takes 20–40 minutes and keeps the CPU busy. Check with `just preview NAME` or `uv run recording.py encode NAME --dry-run` first, and ask before starting a full encode.
- Run `just check NAME` after every encode.

## Finding edit decisions

- Cut points: Whisper timestamps are only accurate to a few hundred milliseconds. Place cuts in pauses found with ffmpeg's `silencedetect` or 20 ms `astats` RMS levels, and have a person listen to the `preview/` clips.
- Masks: `survey/NAME-panel-NN.png` shows the Zoom panel at every keyframe (~30 s apart). Look for camera images other than the presenter's, then sample those stretches second by second to find exact start and end times. A brief camera between two keyframes can be missed.
- Chapters: `survey/NAME-slides.tsv` lists OCR'd slide titles. Section slides are often shown only briefly and can be missing, so compare against the deck source if it is available.
- Banner positions are in raw video pixels (2560×1440 for the current Zoom exports). Check them with the banner still from `just preview`.
- Cleanup: `survey/NAME-cleanup.tsv` lists every filler and pause cut with its raw times. Check by listening to `just preview NAME --excerpt FROM,TO`, not by reading the list. To spare one cut, add a raw time inside it to `keep` under `[cleanup]`. A second CrisperWhisper pass over the cut audio is a cheap objective check: it should find few fillers and no lost words.
- Proofreading: read the edited `output/NAME.srt` and propose only clear mishearings (terms, product and project names, garbled words). Keep spoken grammar and fillers, and do not guess people's names, list them for the user instead.

## Code

- `recording.py` is a uv script (`uv run recording.py --help`). Keep the logic in functions and the CLI thin.
- Format and lint with `uvx ruff format recording.py` and `uvx ruff check recording.py`.
