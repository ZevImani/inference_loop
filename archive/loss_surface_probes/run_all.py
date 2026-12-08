"""
run_all.py  —  Run all loss-surface probe scripts in order.
"""

import subprocess
import sys
import os
import time

SCRIPTS = [
    "00_gradient_landscape_ddim_steps.py",
    "01_loss_surface_slice.py",
    "02_gradient_variance_vs_batch.py",
    "03_gradient_alignment.py",
    "04_loss_vs_distance.py",
    "05_fixed_z_loss_slice.py",
]

HERE = os.path.dirname(os.path.abspath(__file__))


def run(script):
    path = os.path.join(HERE, script)
    print(f"\n{'='*70}")
    print(f"  RUNNING: {script}")
    print(f"{'='*70}\n")
    t0 = time.time()
    result = subprocess.run([sys.executable, path], cwd=HERE)
    elapsed = time.time() - t0
    status = "OK" if result.returncode == 0 else f"FAILED (exit {result.returncode})"
    print(f"\n[{script}]  {status}  ({elapsed:.0f}s)")
    return result.returncode == 0


if __name__ == "__main__":
    overall_start = time.time()
    results = {}
    for script in SCRIPTS:
        results[script] = run(script)

    total = time.time() - overall_start
    print(f"\n{'='*70}")
    print(f"  SUMMARY  ({total:.0f}s total)")
    print(f"{'='*70}")
    for script, ok in results.items():
        print(f"  {'OK  ' if ok else 'FAIL'}  {script}")
