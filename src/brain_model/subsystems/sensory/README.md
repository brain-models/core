# Sensory encoders

**Interface:** [`SensorySubsystem`](../../core/interfaces.py) &nbsp;·&nbsp;
**In:** raw tensor `(B, D_raw)` &nbsp;·&nbsp; **Out:** `SensoryEmbedding`

Encode one raw modality into a fixed-size embedding. Modalities are deliberately kept separate this far into the pipeline so each encoder can be benchmarked and replaced on its own.

## Open question

Right embedding granularity, and whether encoders should be frozen pretrained backbones or co-trained with the rest of the brain.

## Implementations

| Class | File | Notes |
|---|---|---|
| `MLPVisionEncoder / MLPAudioEncoder / MLPSomatosensoryEncoder` | [`mlp_encoders.py`](mlp_encoders.py) | Placeholder MLPs, so the reference brain runs with no external weights. The intended replacements are ViT and wav2vec-style backbones. |

## Benchmark

No benchmark yet. A useful first one: does swapping in a pretrained backbone change anything downstream, or is the rest of the brain insensitive to encoder quality?

## Notes

These three are one file because they are one family differing only in input width. A genuinely different encoder gets its own file.

## External implementations

None yet. Implementations that need a heavy dependency (a model hub, a
checkpoint, a CUDA extension) ship as their own package rather than living
here -- see [CONTRIBUTING.md](../../../../CONTRIBUTING.md#out-of-tree-packages).
List them below so browsing this folder still shows everything that exists:

| Package | Class | Schema | Notes |
|---|---|---|---|

## Adding one

A new file here, two lines in [`__init__.py`](__init__.py), and a row in the
table above. Nothing else in the repo changes, and no other contributor's
file is touched.
