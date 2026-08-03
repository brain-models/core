# Motor

**Interface:** [`MotorSystem`](../../core/interfaces.py) &nbsp;·&nbsp;
**In:** `SelectedAction`, `CerebellarCorrection` &nbsp;·&nbsp; **Out:** `MotorCommand`

Convert a selected action plus cerebellar correction into actuator commands.

## Open question

None open. This is the thinnest subsystem here, and the most likely to be doing too little to deserve being one.

## Implementations

| Class | File | Notes |
|---|---|---|
| `LinearMotorSystem` | [`linear.py`](linear.py) | Linear projection into actuator space, plus the correction. The inverse-model half of the paired-models account, kept separate from the cerebellum's forward model. |

## Benchmark

No benchmark yet.

## Notes

The correction is added in actuator space, so a cerebellum paired with this must be constructed at `actuator_dim`.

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
