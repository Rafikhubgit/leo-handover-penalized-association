#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_all.py -- regenerate the results of the article and compare them with the
reference outputs in results/.

    python run_all.py                    # all steps
    python run_all.py --steps main sgp4  # chosen steps
    python run_all.py --clean            # empty work/ first
"""
import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE, DATA, REF, WORK = ROOT / "code", ROOT / "data", ROOT / "results", ROOT / "work"

STEPS = {                                    # step -> (script, files to compare)
    "main": ("real_geometry_experiments.py",
             ["results_real.txt", "results_real.json", "results_time_diffs.txt"]),
    "sgp4": ("sgp4_validation.py", ["sgp4_validation.txt", "sgp4_validation.json"]),
    "holdout": ("holdout_validation.py",
                ["holdout_validation.txt", "holdout_validation.json"]),
    "figures": ("make_extra_figures.py", []),
    "belt": ("leo_sim.py", ["results_summary.txt"]),
}
ORDER = ["main", "sgp4", "holdout", "figures", "belt"]
IGNORE_LINES = ("runtime/slot",)             # machine-dependent
FLOAT = re.compile(r"-?\d+\.\d+(?:[eE][-+]?\d+)?")


def norm_line(line):
    return FLOAT.sub(lambda m: "%.6f" % round(float(m.group(0)), 6), line.rstrip())


def compare_text(a, b):
    la = [norm_line(x) for x in a.read_text(encoding="utf-8").splitlines()
          if not any(t in x for t in IGNORE_LINES)]
    lb = [norm_line(x) for x in b.read_text(encoding="utf-8").splitlines()
          if not any(t in x for t in IGNORE_LINES)]
    diffs = [(i + 1, x, y) for i, (x, y) in enumerate(zip(la, lb)) if x != y]
    if len(la) != len(lb):
        diffs.append((0, "%d lines" % len(la), "%d lines" % len(lb)))
    return diffs


def json_equal(x, y, path=""):
    if isinstance(x, dict) and isinstance(y, dict):
        if set(x) != set(y):
            return [path + ": different keys"]
        out = []
        for k in x:
            out += json_equal(x[k], y[k], path + "/" + str(k))
        return out
    if isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y):
            return [path + ": different length"]
        out = []
        for i, (u, v) in enumerate(zip(x, y)):
            out += json_equal(u, v, "%s[%d]" % (path, i))
        return out
    if isinstance(x, (int, float)) and isinstance(y, (int, float)) \
            and not isinstance(x, bool) and not isinstance(y, bool):
        return [] if math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9) else \
            ["%s: %r != %r" % (path, x, y)]
    return [] if x == y else ["%s: %r != %r" % (path, x, y)]


def prepare():
    WORK.mkdir(exist_ok=True)
    for p in list(CODE.glob("*.py")) + list(DATA.glob("*.tle")):
        shutil.copy2(p, WORK / p.name)
    if (CODE / "tools").is_dir():
        for p in (CODE / "tools").glob("*.py"):
            shutil.copy2(p, WORK / p.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+", choices=ORDER, default=ORDER)
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()
    if args.clean and WORK.exists():
        shutil.rmtree(WORK)
    prepare()
    ran = [s for s in ORDER if s in args.steps]
    for s in ran:
        script = STEPS[s][0]
        if s == "figures" and not (WORK / "results_real.json").exists() \
                and (REF / "results_real.json").exists():
            shutil.copy2(REF / "results_real.json", WORK / "results_real.json")
            print("[note] results_real.json taken from results/ (step 'main' not run)")
        if not (WORK / script).exists():
            print("[skip] %s: %s not found in code/" % (s, script))
            continue
        print("\n=== step '%s': python %s ===" % (s, script), flush=True)
        t0 = time.time()
        env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        rc = subprocess.call([sys.executable, script], cwd=str(WORK), env=env)
        print("--- step '%s' finished (exit code %d) in %.0f s" % (s, rc, time.time() - t0))
        if rc != 0:
            print("Step failed; fix it before comparing.")
            sys.exit(rc)

    print("\n=== comparison with results/ ===")
    bad = 0
    for s in ran:
        for name in STEPS[s][1]:
            new, ref = WORK / name, REF / name
            if not new.exists() or not ref.exists():
                print("[missing] %s (new: %s, reference: %s)" % (name, new.exists(), ref.exists()))
                bad += 1
                continue
            if name.endswith(".json"):
                diffs = json_equal(json.loads(ref.read_text(encoding="utf-8")),
                                   json.loads(new.read_text(encoding="utf-8")))
            else:
                diffs = compare_text(ref, new)
            if diffs:
                bad += 1
                print("[DIFF]  %s: %d difference(s), first ones:" % (name, len(diffs)))
                for d in diffs[:5]:
                    print("        ", d)
            else:
                print("[match] %s" % name)
    print("\nAll compared files match." if bad == 0 else
          "\n%d file(s) differ or are missing." % bad)
    print("Regenerated outputs are in:", WORK)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
