"""Continue directly from the active image download into training and reporting."""

import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


def main():
    started = time.monotonic()
    status_file = OUT / "not_cat_download_status.json"
    while True:
        status = json.loads(status_file.read_text())
        if status["state"] == "target_reached":
            break
        if status["state"] != "downloading":
            raise RuntimeError(f"Image download stopped before its target: {status}")
        if time.monotonic() - started > 3600:
            raise RuntimeError("Download wait exceeded one hour; inspect downloader progress")
        time.sleep(3)
    print("Image downloads complete; starting the frozen experiment.", flush=True)
    for script in ("run_experiment.py", "summarize_experiment.py"):
        subprocess.run([sys.executable, "-u", str(OUT / script)], cwd=ROOT, check=True)
    print("All requested feasible training runs and result verification are complete.", flush=True)


if __name__ == "__main__":
    main()
