"""Run both binaries on the same CPU, alternating execution order."""
import collections
import os
import statistics
import subprocess
import sys

os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
data = collections.defaultdict(list)
for i in range(30):
    for build in ([0, 1] if i % 2 == 0 else [1, 0]):
        lines = subprocess.check_output([sys.argv[build + 1]], text=True).splitlines()
        assert len(lines) == 8
        for line in lines:
            case, warm, ns, calls, size, ok = line.split(",")
            if build == 1 or case != "singular":
                assert (ok == "true") == (case != "singular"), line
            data[case, warm, build].append((int(ns), int(calls), int(size)))
            print(i, build, line, sep=",")

for case in ("dense", "sparse", "pivot", "singular"):
    for warm in ("false", "true"):
        before, after = [data[case, warm, build] for build in (0, 1)]
        assert len(before) == len(after) == 30
        old, new = [list(map(statistics.median, zip(*v))) for v in (before, after)]
        ratio = statistics.median(y[0]/x[0] for x, y in zip(before, after))
        print(f"LU {case} warm={warm} [ns, calls, allocated bytes] {old} -> {new} paired ratio {ratio:.4f}")
        assert new[1] <= old[1] and new[2] <= old[2], (case, warm, old, new)
        if case == "sparse" and warm == "false":
            assert ratio <= 1.0 and new[0] <= old[0], "256 DOF cold solve regressed"
