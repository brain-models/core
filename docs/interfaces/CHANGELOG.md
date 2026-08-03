# Interface and signal changelog

Every change to `src/brain_model/core/` gets an entry here. Implementation
changes do not — this file is only for the contracts, because those are the
thing the project is actually betting on and the thing an out-of-tree
implementation depends on.

Three kinds of entry, matching the three tiers in `signals.py`:

| Tier | Entry marked | Bumps `SCHEMA_VERSION` | Needs an RFC |
|---|---|---|---|
| Additive | `Added` | no | no |
| Variant | `Variant` | no | no |
| Promotion | `Changed` / `Removed` | **yes** | **yes** |

Only a **promotion** can break an existing implementation. If you are about
to write a `Changed` entry, check first whether the change can be a variant
instead — see `src/brain_model/core/variants/README.md`. Almost always it
can, and then nobody else has to rewrite anything.

---

## Schema v1 — initial

Established by [RFC 0001](../rfcs/0001-initial-interfaces.md). The eleven
subsystem interfaces and their signal types, as described in
[ARCHITECTURE.md](../ARCHITECTURE.md).

### Added

- `SensoryEmbedding`, `GatedSensoryState`, `SalienceTag`,
  `NeuromodulatorState`, `EpisodicRecall`, `WorldModelState`,
  `WorkingMemoryState`, `ActionProposal`, `SelectedAction`, `MotorCommand`,
  `CerebellarCorrection`, `BroadcastState`.
- `SensorySubsystem`, `ThalamusSystem`, `AmygdalaSystem`,
  `NeuromodulationSystem`, `HippocampusSystem`, `PosteriorCortexSystem`,
  `PrefrontalSystem`, `BasalGangliaSystem`, `CerebellumSystem`,
  `MotorSystem`, `GlobalWorkspaceSystem`.

### Variant

- `control_only_wm` — `ControlOnlyWorkingMemoryState` and
  `ControlOnlyPrefrontalSystem`, the account in which working-memory
  content lives in posterior cortex and prefrontal cortex carries only
  control (Sreenivasan & D'Esposito 2019). Status: `proposed`. Coexists
  with `WorkingMemoryState`; nothing was changed to add it.

<!--
Template for a new entry. Newest first, above this comment.

## Schema vN — <one-line summary>          (promotions only)
## Unversioned — <date>                     (additive and variant entries)

### Added | Changed | Removed | Variant
- `TypeName` — what changed and why, one or two lines.
  RFC: docs/rfcs/NNNN-slug.md  (required for Changed/Removed)
  Ripples to: the implementations migrated in the same PR.
-->
