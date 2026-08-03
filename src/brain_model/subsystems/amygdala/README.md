# Amygdala

**Interface:** [`AmygdalaSystem`](../../core/interfaces.py) &nbsp;·&nbsp;
**In:** `GatedSensoryState`, previous prefrontal `regulation` &nbsp;·&nbsp; **Out:** `SalienceTag`

Fast, coarse valence/arousal tagging on a low-latency path. The tag annotates the sensory stream; it never replaces it.

## Open question

**Fast-path-only vs. fast+slow.** LeDoux's low road is well supported in rodents and contested in humans (Pessoa & Adolphs 2010). Should this read gated sensory input only, or also the world model once available?

## Implementations

| Class | File | Notes |
|---|---|---|
| `FastPathAmygdala` | [`fast_path.py`](fast_path.py) | Deliberately shallow -- one hidden layer. The point is asymmetric latency versus posterior cortex, not accuracy. Top-down regulation is suppressive only, matching the inhibitory anatomy. |

## Benchmark

Reaction-latency-to-threat: does fast-path-only beat a posterior-cortex-dependent wiring on time-to-first-response, and how much accuracy does it trade?

## Notes

`SalienceTag` is imprecisely named -- it encodes core affect (valence x arousal). The salience *network* proper is anterior insula + dorsal ACC, which this is not. A per-modality salience signal would be a variant.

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
