"""
The result record every benchmark writes.

One schema, checked into git as JSON under `benchmarks/results/`, so that
comparisons across implementations are possible at all. A benchmark that
prints to stdout can be run; a benchmark that writes one of these can be
compared against a run someone else did six months ago on a machine you
do not have.

Deliberately minimal, and deliberately not tied to a runner. What a
benchmark *is* here -- how tasks are defined, how implementations get
enumerated for a sweep -- is still open, so this file commits only to the
record format, which is the part that must be stable for results to
accumulate. Fixing the runner before there is a single real benchmark
would be guessing.

`provenance` is the part people skip and then regret: a result without the
preparation, schema version and seed that produced it cannot be
reproduced, and a leaderboard of unreproducible numbers is worse than no
leaderboard.
"""
from __future__ import annotations

import json
import pathlib
from dataclasses import asdict, dataclass, field
from typing import Any

RESULT_SCHEMA_VERSION = 1


@dataclass
class BenchmarkResult:
    """One (benchmark, implementation) measurement.

    benchmark: slug of the task, e.g. "thalamus/distractor"
    subsystem: package name under brain_model/subsystems/, or "system" for
        whole-brain benchmarks
    implementation: class name, or the preparation name for whole-brain runs
    metrics: metric name -> value. Name them so higher-is-better is
        obvious, or say so in `notes`.
    provenance: everything needed to re-run this. See `record()`.
    notes: anything a reader needs to interpret the numbers, especially
        known limitations of the run.
    """

    benchmark: str
    subsystem: str
    implementation: str
    metrics: dict[str, float]
    provenance: dict[str, Any] = field(default_factory=dict)
    notes: str = ""
    result_schema_version: int = RESULT_SCHEMA_VERSION

    def save(self, root: str | pathlib.Path = "benchmarks/results") -> pathlib.Path:
        path = pathlib.Path(root) / self.benchmark / f"{self.implementation}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, sort_keys=True) + "\n")
        return path

    @staticmethod
    def load_all(
        root: str | pathlib.Path = "benchmarks/results",
    ) -> list["BenchmarkResult"]:
        """Every checked-in result, for building a comparison table."""
        return [
            BenchmarkResult(**json.loads(p.read_text()))
            for p in sorted(pathlib.Path(root).rglob("*.json"))
        ]


def record(
    benchmark: str,
    subsystem: str,
    implementation: str,
    metrics: dict[str, float],
    *,
    seed: int,
    preparation: str | None = None,
    parameter_count: int | None = None,
    variants: tuple[str, ...] = (),
    notes: str = "",
    environment: str | None = None,
    device: str | None = None,
) -> BenchmarkResult:
    """Build a result with provenance filled in.

    Prefer this over constructing BenchmarkResult directly -- it captures
    the schema version automatically, which is the field most likely to be
    forgotten and the one that makes an old result interpretable after the
    contracts have moved on.

    `environment` and `device` are free-form (e.g. "gcp_vertex", "cuda") --
    this file does not know what environments or devices exist, only that a
    result produced on different hardware is a different provenance and
    should say so. A caller comparing runs across hardware should keep them
    in separate result files rather than relying on this field alone; see
    benchmarks/vla_speech/runtime.py for one convention that does this.
    """
    from brain_model.core.signals import SCHEMA_VERSION

    return BenchmarkResult(
        benchmark=benchmark,
        subsystem=subsystem,
        implementation=implementation,
        metrics=metrics,
        provenance={
            "seed": seed,
            "preparation": preparation,
            "parameter_count": parameter_count,
            "signal_schema_version": SCHEMA_VERSION,
            "variants": list(variants),
            "environment": environment,
            "device": device,
        },
        notes=notes,
    )
