# MODIFICATIONS (AGPLv3 §5(a) notice)

This package is a modified version of the Kinu Tune analysis / edit /
synthesis chain. Lineage: Kinu Tune (Keinoaza), a modified PitchNet
(SessionLoops), itself a HachiTune derivative. The unmodified lineage
was first ported headless as `kinu_cli5_fix.py`; this fork
(`kinu_fork.py`) changes the following, for use by an AI agent
(plan-driven, JSON in/out, numeric QC):

1. **F0 extraction replaced.** RMVPE (PyTorch, runtime Hugging Face
   download, weights not redistributable) → FCPE ONNX, implemented
   after the original `FCPEPitchDetector.cpp` in Kinu Tune's source
   tree. No torch, no network access at runtime.
2. **plan/apply split.** `analyze` writes a notes JSON (the plan);
   `apply` renders from a plan plus optional edits JSON and emits a
   QC report (output F0 re-measured with FCPE and compared against
   the target curve). Pitch correction anchors its delta to the
   ORIGINAL measured base pitch.
3. **Bundled models.** Models are read from the fork-local `models/`
   directory shipped in this package (an installed Kinu Tune is only
   a development fallback, never required).
4. **Time-window effect modes** (`--effects`): `kerokero` (hard tune:
   strength-1 semitone snap + vibrato flattening + instant note
   transitions inside the window) and `vibrato_add` (LFO vibrato
   synthesis on straight notes: per-note onset delay + depth ramp,
   slow rate/depth wobble). Window edges are cosine-blended.
   Effects operate on the final target curve, so they compose with
   `--correct` / `--edits`.
5. **Harmony generation** (`--harmony`): harmony notes reuse the lead
   plan's segmentation and are rendered by direct measured-F0 shift
   against a chord chart; QC verifies chord-tone rate and residual
   pitch error.
6. **Guide-MIDI mode** (`--lead-midi`): note segmentation can be
   taken from a supplied MIDI instead of GAME detection.

Everything else (per-note delta-pitch transforms, mel + PC-NSF-HiFiGAN
resynthesis) follows the original chain's math.
