"""Runs the main count."""
import os, subprocess, sys
for a in (["world"], ["solve", os.environ.get("BASE_MODE", "held_lr.2_x2_s4_h")]):
    if subprocess.run([sys.executable, "-u", "all_heights.py", *a]).returncode: sys.exit("ended at " + " ".join(a))
subprocess.run([sys.executable, "-u", "marks_all.py"])
