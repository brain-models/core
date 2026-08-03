# Neuromodulation

**Interface:** [`NeuromodulationSystem`](../../core/interfaces.py) &nbsp;·&nbsp;
**In:** reward prediction error, `WorldModelState`, `SalienceTag` &nbsp;·&nbsp; **Out:** `NeuromodulatorState`

Compute the global scalar signals broadcast to every other subsystem -- content-free signals that change *how* others gate and learn.

## Open question

**Fixed named channels vs. learned channel count.** Is a small hand-specified set sufficient, or should the number and identity of independent global channels be learned?

## Implementations

| Class | File | Notes |
|---|---|---|
| `NamedScalarNeuromodulation` | [`named_scalar.py`](named_scalar.py) | Four channels following Doya (2002): dopamine = TD error, ACh = learning rate, NE = gain, serotonin = discount. |
| `LearnedChannelNeuromodulation` | [`learned_channels.py`](learned_channels.py) | **STUB.** A sparsity-regularised bank of channels, to see how many get used. |

## Benchmark

Ablate channel count and measure sensitivity. If four is not special, that is worth knowing.

## Notes

This is the least standard part of the architecture relative to mainstream ML, which has no first-class analog of a system-wide content-free modulatory signal. Note also that a learned-channel implementation cannot emit `NeuromodulatorState` at all -- its four fields are named and fixed -- so it needs a variant.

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
