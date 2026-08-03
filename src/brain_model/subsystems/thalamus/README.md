# Thalamus

**Interface:** [`ThalamusSystem`](../../core/interfaces.py) &nbsp;·&nbsp;
**In:** `dict[modality -> SensoryEmbedding]`, `attention_control`, previous `SalienceTag` &nbsp;·&nbsp; **Out:** `GatedSensoryState`

Gate and route sensory streams under top-down attention control, biased by the previous step's affective tag.

## Open question

**Hard routing vs. soft gain** -- which generalises better under distraction? Real thalamic gating is a mix of hard relay-nucleus routing and soft modulatory gain; the canonical `GatedSensoryState` only expresses the latter.

## Implementations

| Class | File | Notes |
|---|---|---|
| `SoftGainThalamus` | [`soft_gain.py`](soft_gain.py) | A learned scalar gain per modality, softmax-normalised across modalities so they compete. |
| `HardRoutingThalamus` | [`hard_routing.py`](hard_routing.py) | **STUB.** Top-k routing. A good first PR -- implement it and run it against SoftGainThalamus on a distractor task. |

## Benchmark

Distraction/interference: several simultaneous streams, one relevant, the rest noise. Accuracy against distractor count.

## Notes

A hard-routing implementation that returns a *subset* of modalities rather than weights cannot express itself in `GatedSensoryState`. That is a signal variant, not a bent implementation -- see `core/variants/README.md`.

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
