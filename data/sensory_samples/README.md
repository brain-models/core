Dataset conventions for `data/sensory_samples`

This folder contains small example sensory data used by the smoke tests
and example scripts. It is intentionally tiny and synthetic; treat it as a
developer-friendly fixture rather than a benchmark dataset.

Layout
- `processed/` — generated .npz files (`train.npz`, `test.npz`) with keys
  `visual`, `auditory`, `somatosensory`, `motor`.
- `raw/` — place raw downloads or recorded CSVs here (not checked into git).
- `scripts/` — helper scripts to build `processed/` files from raw data.
- `sensor_map.json` — maps somatosensory channel indices to body parts.

Signal conventions
- Visual: raw RGB frames, shape (B, 3, H, W). Preparations default to 64x64.
- Auditory: raw waveform snippets, shape (B, S) where S=512 (~1/30s @16kHz).
- Somatosensory (two supported representations):
  - per-sensor time-series: (B, N, T) — N sensors (channels), T samples per
    step; recommended for IMU/joint-like signals.
  - tactile grid: (B, 1, H, W) or (B, H, W) — a taxel/contact map per
    timestep; encoder can buffer time if needed.
- Motor: continuous target vector (B, D_actuator).

Sensor map
- `sensor_map.json` documents which index in the `somatosensory` channel
  corresponds to which body part (e.g. `{"0": "left_wrist", ...}`).
  Use it to build interpretable features or graph-based encoders.

Building example data
Run `scripts/build_examples.py` to create small synthetic `train.npz` and
`test.npz` files that match the default `preparations` encoder shapes.

Converting IMU CSV logs
See `scripts/convert_imu.py` for a small helper that resamples a CSV log
and writes overlapping windows compatible with the per-sensor time-series
representation.

Recommended tools
- numpy, pandas (for CSV parsing), librosa/torchaudio (optional audio
  feature extraction), torchvision/timm (optional backbones).
