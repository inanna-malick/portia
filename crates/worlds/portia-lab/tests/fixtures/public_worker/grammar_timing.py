"""Measure production native compilation and sibling-cache acquisition on recorded grammar shapes."""
import argparse
import hashlib
from importlib.metadata import version
import json
from math import ceil
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns, thread_time_ns

from checkpoint import Checkpoint
from worker_common.grammar import GrammarCache, MATCHER_PARSER_LIMITS


def measure(operation, *args):
    cpu = thread_time_ns()
    start = perf_counter_ns()
    value = operation(*args)
    return value, {"wall_ms": (perf_counter_ns() - start) / 1e6,
                   "thread_cpu_ms": (thread_time_ns() - cpu) / 1e6}


class TimedCache(GrammarCache):
    """Time the existing cold constructor inside exactly one normal acquire."""

    def _compile_matcher(self, ll_tok, lark):
        value, self.native = measure(super()._compile_matcher, ll_tok, lark)
        return value


def distribution(samples):
    def quantiles(key):
        values = sorted(s[key] for s in samples)
        return {"p50": median(values), "p95": values[ceil(.95 * len(values)) - 1], "max": values[-1]}
    return {key: quantiles(key) for key in ("wall_ms", "thread_cpu_ms")}


def benchmark(checkpoint, path, repeats):
    raw = path.read_bytes()

    def decode():
        return json.loads(raw) if path.suffix == ".json" else {"kind": "lark_grammar", "spec": raw.decode()}

    samples = []
    for _ in range(repeats):
        cache = TimedCache(max_entries=1, ll_tokenizer=checkpoint.ll, tokenizer=checkpoint.tokenizer,
                           natural_vocab_limit=checkpoint.width)
        fresh, cold = measure(cache.acquire_matcher, decode())
        if fresh is None:
            return None
        # A new wire request carries a new Python string with identical grammar bytes.
        sibling, warm = measure(cache.acquire_matcher, decode())
        if sibling is fresh or sibling.is_error():
            raise RuntimeError(f"invalid warm matcher for {path}")
        samples.append({"native": cache.native, "cold_acquire": cold, "warm_acquire": warm})
        del fresh, sibling, cache
    metrics = {stage: distribution([s[stage] for s in samples]) for stage in samples[0]}
    return dict(shape=path.name, sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw),
                timings=metrics, samples=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grammars", type=Path, help="public-worker .json archive or exported .lark corpus")
    parser.add_argument("checkpoints", nargs="+", type=Path, help="local Base and Post checkpoint directories")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--cold-ms", type=float, default=350,
                        help="maximum wall time in ms for any cold acquisition (default: 350)")
    parser.add_argument("--warm-ms", type=float, default=5,
                        help="exclusive wall-time limit in ms for every warmed clone (default: 5)")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    files = sorted(p for p in args.grammars.iterdir() if p.suffix in {".lark", ".json"})
    if not files:
        parser.error("grammar directory contains no .lark or .json files")
    rows, passed = [], True
    for path in args.checkpoints:
        checkpoint = Checkpoint(path)
        shapes = [r for f in files if (r := benchmark(checkpoint, f, args.repeats)) is not None]
        if not shapes:
            parser.error("grammar directory contains no constrained matchers")
        maxima = {stage: max(s["timings"][stage]["wall_ms"]["max"] for s in shapes)
                  for stage in ("native", "cold_acquire", "warm_acquire")}
        rows.append(dict(checkpoint=str(path), tokenizer_sha256=checkpoint.sha256, vocabulary=checkpoint.width,
                         maximum_wall_ms=maxima, shapes=shapes))
        passed &= maxima["cold_acquire"] <= args.cold_ms and maxima["warm_acquire"] < args.warm_ms
    receipt = dict(passed=passed, corpus=str(args.grammars.resolve()), llguidance_version=version("llguidance"),
                   cpus=sorted(os.sched_getaffinity(0)), repeats=args.repeats,
                   cold_acquire_ceiling_ms=args.cold_ms, warm_acquire_exclusive_ceiling_ms=args.warm_ms,
                   construction={"class": "LLMatcher", "log_level": 0, "limits": MATCHER_PARSER_LIMITS,
                                 "clone": "LLMatcher.deep_copy", "cache_entries": 1},
                   checkpoints=rows)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
