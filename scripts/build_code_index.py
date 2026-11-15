"""Build a linked catalog of versioned Python modules and frozen source snapshots."""

import ast
from collections import defaultdict
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs/CODE_INDEX.md"


def description(path):
    """Read source as text, without importing it or starting any experiment."""
    source = path.read_text(encoding="utf-8-sig")
    try:
        tree = ast.parse(source)
        doc = ast.get_docstring(tree)
    except SyntaxError:
        doc = None  # A few historical snapshots contain code fragments.
    if doc:
        return " ".join(doc.split()).split(". ")[0].replace("|", "\\|")[:180]
    if path.name == "__init__.py":
        return "Package marker / exports"
    if path.name.startswith("test_"):
        return "Existing implementation checks"
    return "Saved experiment or utility source; see the enclosing study guide"


def main():
    # Include newly added source files as well as already committed files.
    listed = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z",
         "--", "*.py", "*.py.txt"], cwd=ROOT
    ).decode().split("\0")
    paths = sorted({p for p in listed if p and (ROOT / p).is_file()})
    groups = defaultdict(list)
    for name in paths:
        parts = name.split("/")
        group = "/".join(parts[:2]) if parts[0] == "reports" else parts[0]
        groups[group].append(name)
    count_py = sum(p.endswith(".py") for p in paths)
    lines = [
        "# Complete Python code index", "",
        "[Start here](../START_HERE.md) · [Walkthrough](CODE_WALKTHROUGH.md) · "
        "[Experiment guide](EXPERIMENTS.md)", "",
        f"This index covers **{count_py} `.py` files** and "
        f"**{len(paths) - count_py} `.py.txt` source snapshots**. "
        "Report folders include frozen historical copies as well as study-specific drivers.", "",
        "The active pipeline lives in `data/`, `models/`, `training/`, `evaluation/`, "
        "and `inference/`; `scripts/` contains preparation and maintenance tools. "
        "`docs/` builders produce presentation materials. Saved files under "
        "`reports/` belong to the named experiment and may depend on its original environment.", "",
        "Generated from the Git file inventory and source docstrings with "
        "`python scripts/build_code_index.py`. It does not import the indexed code.", "",
        "## Jump to a group", "",
    ]
    order = ["data", "models", "training", "evaluation", "inference", "scripts", "docs"]
    order += sorted(set(groups) - set(order))
    for group in order:
        if group in groups:
            anchor = group.replace("/", "")
            count = len(groups[group])
            unit = "file" if count == 1 else "files"
            lines.append(f"- [{group}](#{anchor}) ({count} {unit})")
    for group in order:
        if group not in groups:
            continue
        lines.extend(["", f"## {group}", "", "| File | Purpose |", "| --- | --- |"])
        for name in groups[group]:
            label = name[len(group) + 1:]
            lines.append(f"| [{label}](../{name}) | {description(ROOT / name)} |")
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT.relative_to(ROOT)}: {len(paths)} source files")


if __name__ == "__main__":
    main()
