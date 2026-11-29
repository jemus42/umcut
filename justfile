# Workshop recording pipeline. Recipes take a recording NAME, i.e. edits/NAME.toml and raw/NAME-raw.*.
# Typical order: new -> transcribe -> words -> survey -> (fill in the config) -> cleanup -> preview -> all.

recording := "uv run recording.py"

default:
    @just --list

# Start a config for raw/NAME-raw.mp4 from the template
new name:
    test -f raw/{{name}}-raw.mp4 || { echo "raw/{{name}}-raw.mp4 not found"; exit 1; }
    test ! -e edits/{{name}}.toml || { echo "edits/{{name}}.toml exists"; exit 1; }
    cp templates/edit.toml edits/{{name}}.toml
    @echo "edits/{{name}}.toml created. Set language and the transcription prompt, then: just transcribe {{name}}"

# Whisper transcript of the raw audio (once per recording, ~6 min per 90 min of audio)
transcribe name *flags:
    {{recording}} transcribe {{name}} {{flags}}

# Verbatim word timestamps with CrisperWhisper, incl. fillers (once per recording, ~45 min per 90 min on an M1 Pro, --device to override)
words name *flags:
    uv run crisper.py {{name}} {{flags}}

# Filler and pause cuts for [cleanup] in the config, to survey/NAME-cleanup.tsv (first run also measures screen motion, ~12 min)
cleanup name *flags:
    {{recording}} cleanup {{name}} {{flags}}

# Slide titles at each slide change (to survey/NAME-slides.tsv) and Zoom panel mosaics in survey/
survey name:
    mkdir -p survey && {{recording}} survey {{name}} | tee survey/$(basename {{name}} .toml)-slides.tsv

# Clips 6 s around each cut and banner stills in preview/
preview name *flags:
    {{recording}} preview {{name}} {{flags}}

# Final 1080p/720p videos with subtitles and chapters in output/ (~20-40 min)
encode name *flags:
    {{recording}} encode {{name}} {{flags}}

# Verify the files in output/ against the config
check name *flags:
    {{recording}} check {{name}} {{flags}}

# Encode, then check
all name: (encode name) (check name)

# After changing subtitle_fixes or subtitle_edits: replace subtitles in output/ without re-encoding (seconds)
subtitles name *flags:
    {{recording}} subtitles {{name}} {{flags}}
