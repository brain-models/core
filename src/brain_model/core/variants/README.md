# Signal and interface variants

A **variant** is a signal or interface that is a genuine alternative to a
canonical one in `../signals.py` / `../interfaces.py` — a different
contract, not a different implementation of the same contract.

Variants exist so that a breaking conjecture never has to break anything.
The canonical type stays exactly as it is, existing architectures keep
importing it and keep working, and the alternative lives here under its own
name. Both can then be implemented, wired into their own architectures, and
benchmarked against each other inside one repo — which is the comparison the
project exists to make, and which a version-numbered replacement would
destroy by removing one side of it.

## When you need one

Try these in order:

1. **Can it be additive?** A new field with a default on the canonical type.
   Old implementations ignore it. No variant, no RFC — just do it.
2. **Can it be an implementation?** If the contract is unchanged and only
   the computation differs, it belongs in `brain_model/subsystems/<name>/`,
   not here.
3. **Otherwise, write a variant.** A field that changes shape or meaning, a
   removed field, a method with a different signature, a subsystem that
   cannot produce the canonical output at all.

## Naming

Name the conjecture, never the version. `PerModalitySalienceTag`, not
`SalienceTagV2`. A reader should be able to tell from the name what claim
the variant is making; `V2` only tells them it came second, and the number
becomes meaningless the moment a third alternative exists that isn't a
successor to either.

The convention is `<Conjecture><CanonicalName>`, so the canonical type it
stands opposite to is still visible: `ControlOnlyWorkingMemoryState` sits
opposite `WorkingMemoryState`.

## What a variant file contains

- A `VARIANT` metadata dict (see `_template.py`): what it replaces, the
  conjecture, its status, and how it would be judged.
- The new dataclass(es) and/or interface(s).
- Nothing else. Implementations go in `brain_model/subsystems/`;
  architectures that wire them go in `brain_model/architectures/`.

A variant needs no RFC — the metadata block *is* the proposal, reviewed in
the PR that adds it. RFCs are only for tier-3 promotion.

## Status lifecycle

`proposed` → `implemented` → `benchmarked` → then either `promoted`
(replaces the canonical type, via an RFC — see `docs/rfcs/`) or `retired`
(lost, kept as a record of what was tried). Nothing is deleted: a variant
that lost is evidence, and deleting it invites someone to propose it again
in a year.

## Cost of leaving one here

Honest about the trade: variants accumulate, and a reader eventually has to
work out which set of types an architecture is speaking. That cost is real
but it is paid by readers of *that* architecture only, and it is much
smaller than the cost of a breaking change that forces every contributor to
rewrite work they did not choose to change.
