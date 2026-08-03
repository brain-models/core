# Contributing

The repo is organised around one rule: **you should be able to contribute
without coordinating with anyone, and without breaking their work.** Almost
every layout decision here follows from that.

```bash
git clone https://github.com/attentiontag/brain-model
cd brain-model
pip install -e ".[dev]"
python example.py
```

`pip install -e .` is required — the package lives under `src/`, so it is
not importable from the working directory. That is intentional: it means
what you run is what an installer gets, and a missing dependency fails for
you before it fails for a user.

---

## Pick your change

| You want to… | Goes in | Needs an RFC? |
|---|---|---|
| Add an implementation of a subsystem | `src/brain_model/subsystems/<name>/` | no |
| Add a whole-system wiring | `src/brain_model/architectures/` | no |
| Add a field to a signal (with a default) | `core/signals.py` | no |
| Change a contract in a breaking way | `core/variants/` — **as a variant** | no |
| Replace a canonical contract outright | `core/` + RFC | **yes** |
| Add a benchmark | `benchmarks/` | no |

Only the last row is heavyweight, and it is the only change that can break
someone else's work.

---

## Adding a subsystem implementation

The common case, and it should take three edits.

1. **New file** in `src/brain_model/subsystems/<subsystem>/`, named after
   the approach rather than the subsystem: `hard_routing.py`, not
   `thalamus2.py`. One implementation per file — that is what keeps two
   contributors' PRs from touching the same lines.
2. **Two lines** in that folder's `__init__.py`: an import, and an entry in
   `IMPLEMENTATIONS`.
3. **A row** in the folder's `README.md`, under Implementations.

You do not edit any architecture, any other implementation, or `core/`. If
your change seems to require it, that is a signal you actually want a
variant — see below.

What a good implementation file carries, following the existing ones:

- A module docstring saying what the approach claims, and how it differs
  from the siblings in the same folder.
- The neuroscience and ML work it comes from, cited to
  `docs/ARCHITECTURE.md#references`.
- Comments on the choices that encode a position, not on the ones that are
  obvious from the code.

If your implementation needs a heavy dependency (a model hub, a checkpoint,
a CUDA extension), ship it as your own package instead — see
[Out-of-tree packages](#out-of-tree-packages). A single modest pure-Python
dependency behind an optional import is fine in-tree.

## Adding an architecture

A wiring is a research claim about the decomposition, so these stay in-tree
where they can be read side by side and run on the same benchmark. Subclass
`Brain`, implement `step()` and `reset()`, add it to
`architectures/__init__.py`, and add a preparation in `preparations.py`.

Keep `step()` readable top to bottom as one function. There is no hook
system on purpose: the wiring *is* the claim, and it should be possible to
read the claim in one sitting.

If your architecture differs from an existing one, change **one thing**.
`WorkspaceCentricBrain` differs from `FeedforwardLoopBrain` in exactly one
edge, which is why a measured difference between them is attributable to
that edge and not to a second change smuggled in alongside it.

## Changing a signal or an interface

Three tiers, cheapest first. Try them in order.

### 1. Additive — just do it

A new field with a default, or a new optional method. Old implementations
ignore it and keep working. No RFC. Add a `### Added` line to
`docs/interfaces/CHANGELOG.md`.

Most contract changes fit here. Try hard to make yours fit.

### 2. A variant — the route for breaking conjectures

If your conjecture genuinely needs a different contract — a field that
changes shape or meaning, a method with a different signature, a subsystem
that cannot produce the canonical output at all — **do not change the
canonical type.** Write a variant.

A variant is a differently-named signal or interface in
`src/brain_model/core/variants/`, coexisting with the canonical one.
Existing architectures keep importing the canonical type and are untouched.
Yours imports the variant. Both are runnable, and they can be benchmarked
against each other in one repo — which is the comparison the project exists
to make, and which a version-numbered replacement destroys by deleting one
side of it.

Concretely:

1. Copy `core/variants/_template.py`, rename it after the conjecture.
2. Fill in the `VARIANT` block — what it stands opposite to, the claim,
   and `decided_by`: what result would settle it. Be specific enough that
   somebody else could run it.
3. Add the module to `VARIANT_MODULES` in `core/variants/__init__.py`.
4. Implement it in a subsystem folder, and wire an architecture that uses
   it. A variant with no implementation is a wish.
5. Add a `### Variant` line to the changelog.

**Name the conjecture, never the version.** `PerModalitySalienceTag`, not
`SalienceTagV2`. A reader should be able to tell what claim the variant
makes from its name; `V2` only says it came second, and the number stops
meaning anything the moment a third alternative appears that is not a
successor to either.

No RFC. The `VARIANT` block is the proposal, and the PR review is the
discussion.

See `core/variants/control_only_wm.py` for a worked example.

### 3. Promotion — expensive on purpose

Making a variant the canonical type. This breaks every implementation that
satisfied the old contract, so:

- An RFC (`docs/rfcs/`), including evidence from running the variant
  against the canonical type.
- A `SCHEMA_VERSION` bump in `core/signals.py`.
- **You migrate every in-tree implementation in the same PR**, including
  files you did not write.
- `SCHEMA_VERSION` updated on affected architectures, and a `### Changed`
  changelog entry describing out-of-tree migration.

That "migrate everyone else's code" rule is load-bearing. It makes breaking
changes expensive enough to be rare, and it means the person proposing the
change prices the ripple before anyone argues about it. It is also why the
RFC template asks for the ripple list up front.

## Adding a benchmark

See `benchmarks/README.md`. Two things matter: write results with
`harness.record()` so provenance is captured, and check the result JSON in.
A benchmark whose numbers live only in a notebook cannot be compared
against anyone else's run.

If you bound coverage — top-N, one seed, a sampled subset — say so in the
result's `notes`. Silent truncation reads as "covered everything".

## Out-of-tree packages

Anything with a heavy dependency ships as its own package implementing the
interfaces from `brain_model.core`. Install it alongside; it is as usable
as anything in-tree, because an architecture consumes a `ThalamusSystem`,
not a file path.

What you lose is discoverability by browsing, which is a real cost. Offset
it by adding a row to the relevant subsystem README's **External
implementations** section — pip name, one line, schema version. Declare
`REQUIRES_SCHEMA` on your classes so a mismatch fails with a clear message.

`pyproject.toml` reserves the `brain_model.implementations` entry-point
group. Nothing reads it yet; declaring it now means packages written today
keep working when programmatic discovery lands.

## Review

`CODEOWNERS` delegates each subsystem folder to its owner, so an
implementation PR does not wait on core review. `core/`, `architectures/`
and this file need a core reviewer — those are the three places where a
change affects people who did not ask for it.

## Testing

There is no contract test suite yet, deliberately: what a shared conformance
suite should assert is still being worked out, and a bad one would ossify
the wrong things. For now, make sure `python example.py` runs and add tests
alongside your implementation if it has invariants worth pinning.
