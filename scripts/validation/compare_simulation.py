"""Run small CLI equivalence checks or paired host benchmarks in fresh processes."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import sysconfig
import time

from cases import CASES, DEFAULT_CASES, arguments


HERE = Path(__file__).resolve().parent


def save(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(root):
    files = {}
    for pattern in (
        "TokenSim/**/*.py",
        "examples/storage/hbf/tokensim_hbf/*.py",
        "tests/fixtures/agentx_weka.jsonl",
        "data/**/*",
    ):
        for path in root.glob(pattern):
            if path.is_file() and "__pycache__" not in path.parts:
                files[str(path.relative_to(root))] = digest(path)
    return dict(root=str(root), sha256=files)


def is_result(path):
    return path.name.startswith(("result_", "agentx_c")) and not path.name.endswith(
        ".trace.json"
    )


def run(root, directory, name, mode):
    directory.mkdir(parents=True)
    flags = arguments(name, root, directory, trace=mode == "verify")
    command = [
        sys.executable,
        "-S",
        str(HERE / "probe.py"),
        str(directory),
        "time" if mode == "time" else "count",
        *flags,
    ]
    # Skip editable installs, which can shadow namespace packages in an archive.
    paths = (root, root / "examples/storage/hbf", sysconfig.get_path("purelib"))
    environment = dict(
        PYTHONPATH=os.pathsep.join(map(str, paths)),
        TOKENSIM_DATA_ROOT=str(root / "data"),
        PYTHONHASHSEED="0",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    save(
        directory / "invocation.json",
        dict(command=command, cwd=str(root), environment=environment),
    )
    log = directory / "run.log"
    with log.open("w") as stream:
        start = time.perf_counter()
        result = subprocess.run(
            command,
            cwd=root,
            env={**os.environ, **environment},
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        elapsed = time.perf_counter() - start
    if result.returncode:
        raise RuntimeError(f"{name} failed in {log}\n{log.read_text()[-1600:]}")
    profile = json.loads((directory / "host.json").read_text())
    (path,) = [p for p in (directory / "results").glob("*.json") if is_result(p)]
    data = json.loads(path.read_text())
    expected = "sim_time_limit" if name == "cutoff" else "completed"
    if data["termination_reason"] != expected:
        raise RuntimeError(f"Expected {expected} in {path}")
    if "agentx_metrics" in data:
        tokens = data["agentx_metrics"]["output_tokens"]
    else:
        if data["notdone"]:
            raise RuntimeError(f"Unfinished requests in {path}")
        tokens = sum(data["decode_lens"])
    observed = round(data["output_token_ps"] * data["duration"])
    if tokens != observed:
        raise RuntimeError(f"{path}: inconsistent token totals {observed} vs {tokens}")
    profile.update(
        wall_s=elapsed,
        loop_s=data["simulator_wall_time"],
        simulated_s=data["simulation_elapsed_s"],
        tokens=tokens,
        tokens_per_s=tokens / elapsed,
        requests=data["request_count"],
        output_bytes=path.stat().st_size,
        trace_bytes=sum(p.stat().st_size for p in path.parent.glob("*.trace.json")),
    )
    if mode != "time" and tokens:
        profile["events_per_token"] = profile["events"] / tokens
    save(directory / "host.json", profile)
    return profile


def artifacts(directory):
    return {
        path.relative_to(directory): digest(path)
        for path in directory.rglob("*")
        if path.is_file() and path.suffix in (".json", ".jsonl", ".txt")
    }


def load(path):
    if path.suffix == ".jsonl":
        return [json.loads(row) for row in path.read_text().splitlines()]
    if path.suffix == ".json":
        value = json.loads(path.read_text())
        if is_result(path):
            del value["simulator_wall_time"]
        return value
    return path.read_text()


def difference(left, right, key="$"):
    if type(left) is type(right):
        if isinstance(left, dict):
            if left.keys() != right.keys():
                return f"{key} different keys: {sorted(left.keys() ^ right.keys())}"
            for k, value in left.items():
                if diff := difference(value, right[k], f"{key}.{k}"):
                    return diff
            return
        if isinstance(left, list):
            if len(left) != len(right):
                return f"{key} lengths {len(left)} vs {len(right)}"
            for i, (a, b) in enumerate(zip(left, right)):
                if diff := difference(a, b, f"{key}[{i}]"):
                    return diff
            return
        if left == right:
            return
    return f"{key}: {str(left)[:150]} vs {str(right)[:150]}"


def compare(expected, actual):
    left, right = artifacts(expected), artifacts(actual)
    if left.keys() != right.keys():
        raise AssertionError(f"{actual}: different files {left.keys() ^ right.keys()}")
    for path, checksum in left.items():
        # Byte-identical traces need no additional in-memory representation.
        if checksum != right[path]:
            if diff := difference(load(expected / path), load(actual / path)):
                raise AssertionError(f"{actual / path}: {diff}")


def summarize(profiles):
    fields = ("wall_s", "loop_s", "peak_rss_kib", "tokens_per_s")
    summary = {}
    for field in fields:
        values = [row[field] for row in profiles]
        summary[field] = dict(
            median=statistics.median(values),
            minimum=min(values),
            maximum=max(values),
        )
    return summary


def check_case(name, roots, out, pairs):
    reference = None
    timed = {label: [] for label in roots}
    samples = {label: {} for label in roots}
    # Verification compares detailed traces. Performance uses an independent
    # counting run and one warmup before collecting uninstrumented timings.
    rounds = ["count", "warmup", *range(pairs)] if pairs else ["verify"]
    for index, rep in enumerate(rounds):
        labels = list(roots)
        if index % 2:
            labels.reverse()
        for label in labels:
            directory = out / name / label / str(rep)
            mode = rep if rep in ("count", "verify") else "time"
            profile = run(roots[label], directory, name, mode)
            if reference is None:
                reference = directory / "results"
            else:
                compare(reference, directory / "results")
            if mode != "time":
                samples[label] = profile
            if isinstance(rep, int):
                timed[label].append(profile)
    if pairs:
        return {
            label: dict(count=samples[label], **summarize(timed[label]))
            for label in roots
        }
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, help="Default: repeat the reference.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=DEFAULT_CASES)
    parser.add_argument(
        "--pairs", type=int, default=0, help="Benchmark pairs after warmup."
    )
    args = parser.parse_args()
    if args.pairs and args.pairs < 5:
        parser.error("performance comparisons require at least five pairs")
    out = args.output.resolve()
    roots = dict(reference=args.reference.resolve())
    if args.candidate:
        roots["candidate"] = args.candidate.resolve()
    else:
        roots["repeat"] = roots["reference"]
    out.mkdir(parents=True)
    packages = {dist.name: dist.version for dist in importlib.metadata.distributions()}
    save(
        out / "inputs.json",
        dict(
            host=platform.platform(),
            python=sys.version,
            packages=packages,
            argv=sys.argv,
            driver={p.name: digest(p) for p in HERE.glob("*.py")},
            sources={label: inventory(root) for label, root in roots.items()},
        ),
    )
    results = {}
    for name in args.cases:
        results[name] = check_case(name, roots, out, args.pairs)
        save(out / "summary.json", results)
        print(f"{name}: matched", flush=True)
    sources = json.loads((out / "inputs.json").read_text())["sources"]
    for label, root in roots.items():
        if sources[label] != inventory(root):
            raise RuntimeError(f"Sources changed during comparison: {root}")


if __name__ == "__main__":
    main()
