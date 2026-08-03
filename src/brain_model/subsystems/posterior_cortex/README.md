# Posterior cortex

**Interface:** [`PosteriorCortexSystem`](../../core/interfaces.py) &nbsp;·&nbsp;
**In:** `GatedSensoryState`, `EpisodicRecall` &nbsp;·&nbsp; **Out:** `WorldModelState`

Slow statistical world-model learning over consolidated experience -- occipital, temporal and parietal association cortex.

## Open question

One world model serving all consumers, or per-consumer read heads?

## Implementations

| Class | File | Notes |
|---|---|---|
| `GRUWorldModel` | [`gru_world_model.py`](gru_world_model.py) | GRU recurrent core with a linear next-state head. A placeholder for a JEPA-style or DreamerV3-style latent world model. |

## Benchmark

This subsystem dominates the parameter budget -- roughly 75% of the reference brain at default dimensions. Any parameter-efficiency claim is mostly a claim about this module, which makes it the first place to look for a cheaper replacement.

## Notes

Named "posterior", not "neocortex": prefrontal cortex *is* neocortex, so a NeocortexSystem beside a PrefrontalSystem would be a whole/part confusion.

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
