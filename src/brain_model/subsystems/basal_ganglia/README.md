# Basal ganglia

**Interface:** [`BasalGangliaSystem`](../../core/interfaces.py) &nbsp;·&nbsp;
**In:** `list[ActionProposal]`, `NeuromodulatorState` &nbsp;·&nbsp; **Out:** `SelectedAction`

Select one action among competing proposals, modulated by dopamine.

## Open question

Scalar value competition, or richer multi-objective selection?

## Implementations

| Class | File | Notes |
|---|---|---|
| `SoftmaxCompetitionBasalGanglia` | [`softmax_competition.py`](softmax_competition.py) | Softmax over proposer value estimates, dopamine as inverse temperature. Parameter-free. |

## Benchmark

Bandit-style explore/exploit: vary dopamine-driven temperature, measure regret over time.

## Notes

Has zero parameters at present, which makes it a clean place to test whether learned selection beats a fixed rule.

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
