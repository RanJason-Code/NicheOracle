"""Dispatch a reproduction step without depending on the working directory."""

import argparse
import subprocess
import sys

from nicheoracle_paths import REPOSITORY


def run(description, stages):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--steps", nargs="+", choices=("check", "verify", "run"), default=["check", "verify"])
    parser.add_argument("--stage", choices=stages, default=next(iter(stages)))
    flags, forwarded = parser.parse_known_args()
    if forwarded and "run" not in flags.steps:
        parser.error("Experiment arguments require --steps run")
    if forwarded[:1] == ["--"]:
        forwarded = forwarded[1:]
    commands = {
        "check": [sys.executable, REPOSITORY / "reproduction" / "nicheoracle_paths.py"],
        "verify": [sys.executable, REPOSITORY / "reproduction" / "verify_reported_tables.py"],
        "run": [sys.executable, REPOSITORY / "experiments" / stages[flags.stage], *forwarded],
    }
    for step in flags.steps:
        status = subprocess.run(commands[step], check=False).returncode
        if status:
            return status
    return 0
