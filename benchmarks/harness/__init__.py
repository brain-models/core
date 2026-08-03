"""Shared benchmark plumbing.

Currently just the result record. The runner -- how tasks are declared, how
a sweep enumerates implementations -- is deliberately not designed yet:
there is no real benchmark to design it against, and guessing would produce
an abstraction that the first actual benchmark then fights.

What is fixed now is the record format, because that is the piece that has
to be stable for results to accumulate and be comparable.
"""
from brain_model.core.signals import SCHEMA_VERSION as SIGNAL_SCHEMA_VERSION  # noqa: F401

from .result import RESULT_SCHEMA_VERSION, BenchmarkResult, record

__all__ = ["BenchmarkResult", "record", "RESULT_SCHEMA_VERSION"]
