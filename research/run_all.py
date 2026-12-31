"""Rerun every test once the downloads are in place, about 10 minutes on a 28-core PC.

    cd research/data
    python ../run_all.py            all steps
    python ../run_all.py try15      from the first step with that name on

Each step's output goes to research/results. Steps in one group do not depend on each other and run side by side.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
GROUPS = [
    [("insiders", "sec", "ins.pkl"), ("parse_hand",), ("ratings_hand",), ("parse", "fin", "u.json", "filings.pkl")],
    [("build",)],
    [("try01_12", "5"), ("try01_12", "10"), ("try01_12", "15"), ("power",), ("power2",), ("fin_check",)],
    [("try13",)],
    [("build_rich",), ("ratings_check",), ("ratings_drift",)],
    [("diagnose_size",)],
    [("diagnose_inputs",)],
    [("sel",)],
    [("try14",), ("diagnose_ranking",)],
    [("ratings_report",), ("try15",)],
    [("try15_controls",), ("try15_sanity",)],
    [("try16",)],
    [("try17",)],
    [("try17_doubts",)],
]
CHECKS = {"insiders", "parse", "parse_hand", "ratings_hand", "build", "build_rich", "ratings_check", "fin_check", "try14"}
QUIET = {**os.environ, "PYTHONWARNINGS": "ignore"}  # library warnings would print this PC's folders into the results
READS_DOWNLOADS = {"parse"}  # run with -I, so a downloaded file can never be imported as code


def run(group: list[tuple]) -> bool:
    started, jobs = time.time(), []
    for name, *args in group:
        folder = Path("logs") if name in CHECKS else HERE / "results"
        folder.mkdir(exist_ok=True)
        path = folder / ("_".join([name, *args]) + ".txt" if name == "try01_12" else f"{name}.txt")
        flags = ["-I"] if name in READS_DOWNLOADS else []
        with path.open("w", encoding="utf-8") as out:
            command = [sys.executable, "-X", "utf8", *flags, str(HERE / f"{name}.py"), *args]
            jobs.append((name, path, subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, env=QUIET)))
    failed = [f"{name} (see {path})" for name, path, job in jobs if job.wait()]
    print(f"{', '.join(name for name, *_ in group)}: {time.time() - started:.0f} s", *failed, flush=True)
    return not failed


if __name__ == "__main__":
    groups = GROUPS
    if len(sys.argv) > 1:
        first = next(i for i, group in enumerate(GROUPS) if any(step[0] == sys.argv[1] for step in group))
        groups = GROUPS[first:]
    for group in groups:
        if not run(group):
            sys.exit("Stopped: a step failed.")
