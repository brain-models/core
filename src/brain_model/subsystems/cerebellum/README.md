# Cerebellum

**Interface:** [`CerebellumSystem`](../../core/interfaces.py) &nbsp;·&nbsp;
**In:** efference copy, feedback (or None) &nbsp;·&nbsp; **Out:** `CerebellarCorrection`

Forward-model error correction and timing refinement. Generic over what is being corrected.

## Open question

**One shared corrector or one per subsystem?** Ito (2008) argues cerebellar internal models correct cognitive computation too, not only motor.

## Implementations

| Class | File | Notes |
|---|---|---|
| `ForwardModelCerebellum` | [`forward_model.py`](forward_model.py) | Predicts expected feedback from the efference copy; the correction is the residual, or the anticipated adjustment in predictive-only mode. |

## Benchmark

No benchmark yet. The one-vs-many question needs a task with both motor and cognitive error to correct.

## Notes

Deliberately not motor-specific, so it can be reused as a probe for the one-vs-many question.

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
