"""Check that the scoring scripts reject corrupt and incomplete runs."""
from pathlib import Path
import subprocess
import sys

raw = Path("results/raw.csv").read_text().splitlines()
edit = Path("results/edit.csv").read_text().splitlines()
for name, script, lines in [
    ("missing", "verify.py", raw[:-1]),
    ("duplicate", "verify.py", raw + raw[1:2]),
    ("unit_error", "verify.py", raw[:-1] + [raw[-1][:-1] + "3"]),
    ("wrong_day", "check_edit.py", [s.replace("0,2,2,3,", "0,2,2,1,") for s in edit]),
]:
    run = subprocess.run([sys.executable, script, "/dev/stdin"],
                         input="\n".join(lines)+"\n", text=True, capture_output=True)
    expected = "ValueError:" if script == "check_edit.py" else "AssertionError"
    if run.returncode != 1 or expected not in run.stderr:
        raise RuntimeError((name, run.stderr))
    print(name, run.stderr.splitlines()[-1])
