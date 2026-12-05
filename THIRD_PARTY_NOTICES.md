# THIRD PARTY NOTICES

## Code

- **kinu_fork.py** — AGPLv3 (see `LICENSE`). Derived from Kinu Tune
  by **Keinoaza**, a modified PitchNet (**SessionLoops**), itself a
  HachiTune derivative. Modifications made for this fork are listed
  in `MODIFICATIONS.md`.

## Model weights (NOT covered by the code license)

- **GAME** (`models/GAME/*.onnx`, `models/GAME/config.json`) —
  **CC BY-NC-SA 4.0**, OpenVPI. Full license text:
  `LICENSE-CC-BY-NC-SA-4.0.txt`.
- **PC-NSF-HiFiGAN** (`models/pc_nsf_hifigan.onnx`) —
  **CC BY-NC-SA 4.0**, OpenVPI. Full license text:
  `LICENSE-CC-BY-NC-SA-4.0.txt`.
- **FCPE** (`models/fcpe.onnx`) — **MIT**.
- `models/cent_table.bin`, `models/mel_filterbank.bin` — lookup
  tables used by the fork code; distributed under the code license.

Because the GAME and PC-NSF-HiFiGAN weights are NonCommercial,
**this package as a whole is for non-commercial use**, and it is
distributed separately from any paid product.

RMVPE is **not** used and **not** bundled (no redistribution
license); F0 extraction is FCPE only.

## Runtime dependencies (not bundled)

- numpy — BSD-3-Clause
- scipy — BSD-3-Clause
- SoundFile / libsndfile — BSD-3-Clause / LGPL-2.1
- onnxruntime — MIT
