# Working between Mac and Windows

This repository compares separate CNN and ViT classifiers for cat versus non-cat.

Before switching computers, save your edits, review Changes in GitHub Desktop, commit with a clear summary, and Push origin. On the other computer, use Fetch origin and Pull origin before editing. GitHub syncs commits; unsaved changes and uncommitted files stay local. Avoid editing the same files on both computers before pushing and pulling.

Mac checkout: `/Users/maxnguyen/Developer/cat-cnn-vit`. The old Desktop paths `Bruh Moment` and `Boy` now point to this same checkout, so the earlier Codex project/chat also reaches the GitHub code. Open GitHub Desktop through the Developer path because macOS restricts its Desktop-folder access.
Windows checkout: `C:\Users\maxhu\Documents\GitHub\cat-cnn-vit`.

Use a separate `.venv` on each computer. Do not copy the Mac virtual environment to Windows. Python 3.12 is recommended. Install `requirements.txt`; for heatmaps also install `requirements-analysis.txt`.

The existing `runs/` contain saved checkpoints, configurations, manifests, histories, predictions and metrics. They are historical evidence; do not rewrite them. Their recorded absolute paths describe the original Mac run. New scripts should resolve image IDs beneath the current checkout.

Raw downloaded photographs and large upstream annotation CSVs are outside Git commit history. See `docs/DATA_RESTORE.md` for the GitHub release archive and restoration instructions.

## Quick start

Mac: `python3 -m venv .venv`, then `.venv/bin/python -m pip install -r requirements.txt`.

Windows PowerShell: `py -3.12 -m venv .venv`, then `.venv\Scripts\python.exe -m pip install -r requirements.txt`.

Run the model/metric checks with `python -m unittest discover -s evaluation -p "test_*.py"` using the virtual environment's Python.
