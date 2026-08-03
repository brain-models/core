# Hippocampus

**Interface:** [`HippocampusSystem`](../../core/interfaces.py) &nbsp;·&nbsp;
**In:** query state, `NeuromodulatorState`; episodes on write &nbsp;·&nbsp; **Out:** `EpisodicRecall`

Fast episodic encoding, retrieval and replay. The fast-episodic half of complementary learning systems, against posterior cortex's slow-statistical half.

## Open question

**Prioritized vs. uniform replay.** `priorities` already records per-episode encoding strength, so the ablation is a small change in `replay()`.

## Implementations

| Class | File | Notes |
|---|---|---|
| `RingBufferHippocampus` | [`ring_buffer.py`](ring_buffer.py) | Fixed-capacity ring buffer, cosine-similarity soft retrieval. ACh sets the encoding/retrieval balance; amygdalar arousal sets write priority. |

## Benchmark

Recall under interference: write many episodes, query for one after intervening writes. Capacity and precision across implementations.

## Notes

`write`, `forward` and `replay` are separate methods because encoding, retrieval and offline consolidation are believed to be distinct operations. Keeping them separate makes that testable rather than assumed.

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
