"""Run a list of commands sequentially (each line of a sweep file), logging to data/experiments/satisfaction/.

python sweep.py SWEEPFILE   # lines: <logname> <script.py> <args...>; '#' comments
"""

import subprocess
import sys
from pathlib import Path

from common import OUT

HERE = Path(__file__).parent
PY = r"D:\Dev\krillion-solved\.venv\Scripts\python.exe"

for line in Path(sys.argv[1]).read_text().splitlines():
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    name, *cmd = line.split()
    with open(OUT / f"{name}.log", "w") as log:
        rc = subprocess.call([PY, "-u", *cmd], cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
    with open(OUT / "sweep_status.log", "a") as st:
        st.write(f"{name} rc={rc}\n")
