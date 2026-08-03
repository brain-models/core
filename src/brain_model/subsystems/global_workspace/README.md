# Global workspace

**Interface:** [`GlobalWorkspaceSystem`](../../core/interfaces.py) &nbsp;·&nbsp;
**In:** `dict[writer -> (B, common_dim)]` &nbsp;·&nbsp; **Out:** `BroadcastState`

A capacity-limited shared workspace any subsystem can write to and any can read from.

## Open question

**Is the bottleneck computationally necessary, or an interpretability convenience?** This is the one open question in the repo that a single clean A/B can settle.

## Implementations

| Class | File | Notes |
|---|---|---|
| `AttentionBottleneckWorkspace` | [`attention_bottleneck.py`](attention_bottleneck.py) | Few slots attending over all contributions, so writers compete for access. |
| `BypassWorkspace` | [`bypass.py`](bypass.py) | The control condition: mean of all contributions, no capacity limit, no parameters. Parameter-free by design so the comparison is not confounded by size. |

## Benchmark

Run `WorkspaceCentricBrain` with each on the same task. Equal scores mean the bottleneck is doing no computational work. `BroadcastState.contribution_weights` records which subsystems actually won access.

## Notes

Unlike every other subsystem, this one is not an edge between two named modules, and whether it is on the critical path is the architecture's choice. `FeedforwardLoopBrain` takes none; `WorkspaceCentricBrain` routes prefrontal input through it.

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
