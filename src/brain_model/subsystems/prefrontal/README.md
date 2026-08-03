# Prefrontal cortex

**Interface:** [`PrefrontalSystem`](../../core/interfaces.py) &nbsp;·&nbsp;
**In:** `WorldModelState`, goal, `NeuromodulatorState` &nbsp;·&nbsp; **Out:** `WorkingMemoryState`, `ActionProposal`s

Working memory, goal maintenance and planning; emits top-down attention control and affect regulation.

## Open question

**Bounded vs. unbounded working memory** -- should capacity be architecturally limited, echoing ~4-7 human items, or only implicitly regularised?

## Implementations

| Class | File | Notes |
|---|---|---|
| `SlotBasedPrefrontal` | [`slot_based.py`](slot_based.py) | Fixed slots updated by cross-attention from the world state, one action head per slot so slots compete. NE scales the update gain. |

## Benchmark

Delayed match-to-sample with a distractor during the delay. Sweep slot count and posterior-cortex width separately.

## Notes

A live variant disputes this module's premise: `core/variants/control_only_wm.py` holds the account in which WM *content* lives in posterior cortex and prefrontal cortex carries only control (Sreenivasan & D'Esposito 2019). Implementing it is an open PR.

Prefrontal cortex is also not one thing -- dlPFC, vlPFC, OFC/vmPFC and ACC are collapsed into this one interface. Splitting it is a live design question.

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
