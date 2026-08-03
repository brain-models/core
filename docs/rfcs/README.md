# RFCs

An RFC is required for exactly one kind of change: **promoting a variant to
replace a canonical signal or interface** in `src/brain_model/core/`. That
is the only change in this repo that can break someone else's work, so it
is the only one that gets a heavyweight process.

Everything else — a new subsystem implementation, a new architecture, a new
variant, an additive field — needs no RFC. Open the PR.

If you are here because you want to change an interface, read
[`core/variants/README.md`](../../src/brain_model/core/variants/README.md)
first. A variant gets your alternative contract into the repo, runnable and
benchmarkable, without breaking anything and without this process. Promote
it later, once there is evidence.

## How it works

1. Copy `0000-template.md` to `NNNN-short-slug.md`.
2. Open a PR containing **only that file**. No code.
3. `NNNN` is that PR's own number — open the PR first, then rename the
   file. Avoids two people racing for the same number.
4. Discussion happens in PR review, so the reasoning stays permanent,
   linkable and searchable instead of evaporating in chat.
5. Merged = accepted. The implementation PR follows and links back.

## Status

Frontmatter carries `Status:` — `Draft`, `Accepted`, `Implemented`,
`Rejected`, or `Superseded by NNNN`. Later PRs update it, so this folder
stays a current map rather than an archive.

**Rejected RFCs get merged too**, with a rationale paragraph. Most projects
just close them; here the record of "this decomposition was considered and
here is why not" is worth as much as the accepted ones, and it stops the
same proposal recurring every six months.

## Index

| RFC | Title | Status |
|---|---|---|
| [0001](0001-initial-interfaces.md) | Initial subsystem interfaces and signals | Implemented |
