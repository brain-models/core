---
RFC: NNNN
Title:
Author:
Status: Draft
Schema version after this change:
---

# NNNN — Title

> Only needed to **promote a variant** into `core/signals.py` or
> `core/interfaces.py`, replacing a canonical type. If you are proposing a
> new alternative contract rather than replacing one, you want a variant,
> not an RFC — see `src/brain_model/core/variants/README.md`. Delete this
> block before submitting.

## Summary

One paragraph. What canonical type is being replaced, and by what.

## The variant being promoted

Which variant in `core/variants/`, how long it has existed, and its
current status. Promoting something that was never a variant needs
justifying: it means asking everyone to migrate for a contract that has
never been run.

## Evidence

The results that justify making this the default. A benchmark comparing
the variant against the canonical type on the question in the variant's
`decided_by` field, with the preparations and seeds used.

This is the section that carries the RFC. A promotion is a claim that one
contract is better than another, and "better" here has to mean measured,
not argued — the whole point of allowing variants to coexist is that the
comparison is runnable.

## Ripple

Everything the promotion PR has to change:

- [ ] Signals/interfaces touched
- [ ] In-tree implementations that no longer satisfy the contract
- [ ] Architectures affected
- [ ] Benchmarks whose results are invalidated
- [ ] Known out-of-tree packages that will break

The contributor migrates all in-tree items in the promotion PR, including
files they did not write. Price this before proposing.

## What this unblocks

The experiment or capability that the canonical type currently prevents.
"Cleaner" is not a reason: a promotion costs every out-of-tree
implementer, and a variant already gives you the contract without that
cost. What justifies a promotion is that the *default* being wrong is
itself harmful — new contributors building against it, benchmarks
measuring the wrong thing.

## Alternatives

Say explicitly why the change cannot be additive, and why the variant
should not simply remain a variant indefinitely. Both are cheaper.

## Out-of-tree migration

What an external implementer has to do, concretely enough to paste into
the changelog entry.
