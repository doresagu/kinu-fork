# kinu_fork — plan-driven vocal pitch editor (engine package)

The pitch-correction / harmony engine of the "throw it at Muse"
mix kit (steps 2 and 6). It analyses a vocal take into an editable
**plan** (notes JSON), then renders corrections, edits, harmonies
and effects from the plan, verifying the result numerically
(output F0 is re-measured and compared with the target curve).

This package is **free and for non-commercial use** (the bundled
GAME / PC-NSF-HiFiGAN weights are CC BY-NC-SA 4.0). It is
distributed separately from the paid kit. Code: AGPLv3 — see
`LICENSE`, `MODIFICATIONS.md`, `THIRD_PARTY_NOTICES.md`.

## Contents

| Path | What |
|---|---|
| `kinu_fork.py` | the engine (single file) |
| `models/` | FCPE (MIT), GAME + PC-NSF-HiFiGAN (CC BY-NC-SA 4.0), tables |
| `LICENSE` | AGPLv3 full text (code) |
| `LICENSE-CC-BY-NC-SA-4.0.txt` | weights license full text |
| `MODIFICATIONS.md` | what this fork changes (AGPL §5(a)) |
| `THIRD_PARTY_NOTICES.md` | component / license inventory |
| `EDITOR.md` | about the plan editor |
| `SHA256SUMS.txt` | integrity hashes for every file |

## Requirements

- Python 3.11+
- `pip install numpy scipy soundfile onnxruntime` (CPU is fine)

## Quick start

```text
# 1. analyse a take into a plan
python kinu_fork.py analyze take.wav --plan plan.json

# 2. render from the plan (pitch correction against the plan)
python kinu_fork.py apply take.wav --plan plan.json --out out.wav --correct

# optional JSONs: --edits edits.json  --harmony chart.json
#                --effects fx.json    --qc qc.json
```

The plan is plain JSON (`{version, tool, source, sr, hop,
duration_s, notes: [{start, end, midi, voiced}]}`) — edit it with
the bundled plan editor (see `EDITOR.md`), by hand, or through
your Muse, then re-render. Every render reports QC numbers;
the final judge is always your ear.

## Notes

- A usage video (`editor_usage_video.mp4`) is bundled in this
  package and walks through every editor gesture.
- If the editor feels awkward, ask your own Muse to adapt it to
  your hands — that is an intended use.
