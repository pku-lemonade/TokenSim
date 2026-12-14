"""Run a selected checkout in a fresh process and capture host costs separately."""

import gc
import json
import os
from pathlib import Path
import sys
from weakref import WeakValueDictionary

import simpy

from TokenSim.cli import build_parser, main


def peak_rss_kib():
    # getrusage can carry the parent process peak across exec on Linux.
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1])
    raise RuntimeError("VmHWM missing from process status")


def run():
    root = Path.cwd()
    directory, mode, *flags = sys.argv[1:]
    # Keep paths embedded in the output identical across independent processes.
    os.chdir(directory)
    events = 0
    step = simpy.Environment.step

    def counted_step(env):
        nonlocal events
        if env._queue:
            events += 1
        step(env)

    if mode == "count":
        from TokenSim.workload.user_request import Request

        live = WeakValueDictionary()
        peak = 0
        initialize = Request.__post_init__

        def counted_init(request):
            nonlocal peak
            initialize(request)
            live[id(request)] = request
            peak = max(peak, len(live))

        Request.__post_init__ = counted_init
        simpy.Environment.step = counted_step

    engine = main(build_parser().parse_args(flags))
    profile = {"peak_rss_kib": peak_rss_kib()}
    if mode == "count":
        profile["events"] = events
        profile["peak_live_requests"] = peak
        gc.collect()
        counts = {}
        for obj in gc.get_objects():
            cls = type(obj)
            if isinstance(cls.__module__, str) and cls.__module__.startswith(
                ("TokenSim.", "simpy.")
            ):
                counts[cls.__name__] = counts.get(cls.__name__, 0) + 1
        profile["retained"] = counts
        profile["pending_events"] = len(engine.env._queue)
    for name, module in tuple(sys.modules.items()):
        if name.startswith(("TokenSim", "tokensim_hbf")):
            path = getattr(module, "__file__", None)
            if path and not Path(path).resolve().is_relative_to(root):
                raise RuntimeError(f"Unexpected source for {name}: {path}")
    Path("host.json").write_text(json.dumps(profile, sort_keys=True))


if __name__ == "__main__":
    run()
