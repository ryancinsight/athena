"""Compare identical release probes run on one hosted runner.

Iteration count, achieved true residual and hierarchy size are deterministic
regressions. Wall-clock ratios are evidence, not arbitrary noisy thresholds.
"""
import argparse
import math
import pathlib
import statistics

EXPECTED_FIXTURES = {
    "dominant-tridiagonal-128",
    "poisson-1d-512",
    "poisson-2d-16",
    "poisson-2d-32",
}
INT_FIELDS = {"n", "levels", "setup_ns", "apply_ns", "pcg_ns", "iterations"}
REQUIRED_FIELDS = INT_FIELDS | {"residual"}


def read_run(path):
    rows = {}
    for line in path.read_text().splitlines():
        if "AMG_QUALIFY " not in line:
            continue
        words = line.split("AMG_QUALIFY ", 1)[1].split()
        fixture = words[0]
        if fixture in rows:
            raise ValueError(f"Duplicate fixture {fixture} in {path}")
        fields = dict(word.split("=", 1) for word in words[1:])
        if set(fields) != REQUIRED_FIELDS:
            raise ValueError(f"Malformed fields for {fixture}: {fields}")
        row = {
            key: int(value) if key in INT_FIELDS else float(value)
            for key, value in fields.items()
        }
        if not math.isfinite(row["residual"]) or not 0 <= row["residual"] <= 1.01e-8:
            raise ValueError(f"Independent true residual failed: {fixture} {row}")
        if any(row[field] <= 0 for field in INT_FIELDS):
            raise ValueError(f"Invalid/nonpositive probe value: {fixture} {row}")
        rows[fixture] = row
    if set(rows) != EXPECTED_FIXTURES:
        raise ValueError(f"Missing or unexpected fixtures in {path}: {set(rows)}")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=pathlib.Path, nargs="+", required=True)
    parser.add_argument("--candidate", type=pathlib.Path, nargs="+", required=True)
    args = parser.parse_args()
    baseline = [read_run(path) for path in args.baseline]
    candidate = [read_run(path) for path in args.candidate]
    if len(baseline) != len(candidate) or len(baseline) < 2:
        raise ValueError("At least two interleaved runs per revision are required")

    output = [
        "| Fixture | Levels | PCG iterations B → C | Worst true residual B / C | "
        "Setup B → C (ns) | Warm apply B → C (ns) | PCG B → C (ns) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    regressions = []
    for fixture in sorted(EXPECTED_FIXTURES):
        before = [run[fixture] for run in baseline]
        after = [run[fixture] for run in candidate]
        for key in ("n", "levels"):
            if len(set(row[key] for row in before + after)) != 1:
                regressions.append(f"{fixture}: changed {key}")
        counts = [{row["iterations"] for row in revision} for revision in (before, after)]
        if any(len(count) != 1 for count in counts):
            regressions.append(f"{fixture}: nondeterministic iterations within a revision")
        b_iter = max(counts[0])
        c_iter = max(counts[1])
        if c_iter > b_iter:
            regressions.append(f"{fixture}: PCG iterations {b_iter} → {c_iter}")

        def timing(key):
            old = statistics.median(row[key] for row in before)
            new = statistics.median(row[key] for row in after)
            return f"{old:,.0f} → {new:,.0f} ({new/old:.3f}×)"

        output.append(
            f"| {fixture} | {before[0]['levels']} → {after[0]['levels']} | "
            f"{b_iter} → {c_iter} | "
            f"{max(row['residual'] for row in before):.4e} / "
            f"{max(row['residual'] for row in after):.4e} | "
            f"{timing('setup_ns')} | {timing('apply_ns')} | {timing('pcg_ns')} |"
        )

    print("\n".join(output))
    if regressions:
        raise SystemExit("AMG numerical regression: " + "; ".join(regressions))


if __name__ == "__main__":
    main()
