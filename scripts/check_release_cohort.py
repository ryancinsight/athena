#!/usr/bin/env python3
"""Check Athena's explicitly scoped release cohort without arming publishing."""

import argparse
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parent.parent
EXPECTED = {"athena-core", "athena-krylov", "athena-hephaestus", "athena-leto"}


def unique_entries(pairs):
    entries = {}
    for name, version in pairs:
        if name in entries:
            raise ValueError(f"duplicate release cohort package: {name}")
        entries[name] = version
    return entries


def check(workflow, metadata):
    # This repository intentionally declares one literal single-quoted JSON cohort.
    matches = re.findall(r"^\s*cohort-json:\s*'(\{[^\n]*\})'\s*$", workflow, re.M)
    if len(matches) != 1:
        raise ValueError("expected one literal release cohort")
    cohort = json.loads(matches[0], object_pairs_hook=unique_entries)
    workspace = set(metadata["workspace_members"])
    publishable = {
        package["name"]: package["version"]
        for package in metadata["packages"]
        if package["id"] in workspace and package["publish"] in (None, ["crates-io"])
    }
    if cohort.keys() != EXPECTED:
        missing = sorted(EXPECTED - cohort.keys())
        extra = sorted(cohort.keys() - EXPECTED)
        raise ValueError(f"release cohort scope drift: missing {missing}; extra {extra}")
    for name, version in cohort.items():
        if publishable.get(name) != version:
            raise ValueError(
                f"{name}@{version} does not match a publishable manifest "
                f"(found {publishable.get(name)!r})"
            )

    return cohort


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit-json", action="store_true")
    args = parser.parse_args()
    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"],
        cwd=ROOT,
    ))
    try:
        cohort = check((ROOT / ".github/workflows/rust-release.yml").read_text(), metadata)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    if args.emit_json:
        print(json.dumps(cohort, separators=(",", ":")))


if __name__ == "__main__":
    main()
