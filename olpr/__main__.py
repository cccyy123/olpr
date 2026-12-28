"""Run from the repository root with python -m olpr."""
import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["all", "archive", "finite", "plot"])
    parser.add_argument("--config", type=Path, default=Path("configs/paper.json"))
    parser.add_argument("--out", type=Path, default=Path("outputs/review"))
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    data = args.out / "data"
    if args.step in ("all", "archive"):
        from .archive import extract
        extract(cfg, data)
        (data/"archive_design.json").write_text(json.dumps(
            {k: cfg[k] for k in ("archive", "dimensions")}, indent=2) + "\n")
    if args.step in ("all", "finite"):
        from .runner import run
        run(cfg, data)
    if args.step in ("all", "plot"):
        from .summary import results
        from .figures import draw
        if json.loads((data/"design.json").read_text()) != cfg:
            raise ValueError("Re-run finite with the requested design before plotting.")
        archive_design = json.loads((data/"archive_design.json").read_text())
        if archive_design != {k: cfg[k] for k in ("archive", "dimensions")}:
            raise ValueError("Archive selection has changed. Run archive first.")
        frames = results(data)
        draw(*frames, args.out)
        sources = [*Path("exp_results").glob("exp*/results/results_test*.json*")]
        sources = [p for p in sources if p.parts[1] in ("exp40","exp42","exp43")]
        inputs = sorted([*sources, *data.glob("*.csv"), *data.glob("*.npz"), *Path("olpr").glob("*.py"), args.config])
        hashes = {}
        for p in inputs:
            with p.open("rb") as f:
                hashes[str(p)] = hashlib.file_digest(f, "sha256").hexdigest()
        meta = dict(python=platform.python_version(), versions={p: version(p) for p in
                    ("numpy","pandas","scipy","matplotlib")}, sha256=hashes)
        (args.out/"manifest.json").write_text(json.dumps(meta, indent=2)+"\n")
        print(f"Saved {args.out}/figures.pdf and individual figures")


if __name__ == "__main__":
    main()
