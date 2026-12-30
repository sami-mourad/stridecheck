"""Preview, execute, recount or replay the M2–M5 walking study."""

import argparse
import json
from pathlib import Path

from stridecheck.walking import study


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--verify", action="store_true")
    p.add_argument("--replay", action="store_true", help="Rerun each trajectory with saved models")
    p.add_argument("--reference", type=Path)
    p.add_argument(
        "--export-tables", type=Path, help="Copy only public measurements to a fresh directory"
    )
    a = p.parse_args()
    if (a.reference or a.replay or a.export_tables) and not a.verify:
        p.error("Use --verify for replay, comparison and table export")
    if a.execute:
        study.execute(a.output)
    elif a.verify:
        result = study.result(a.output, a.replay, a.reference)
        if a.export_tables:
            study.export_tables(a.output, a.export_tables)
        print(json.dumps(result, allow_nan=False, indent=2))
    else:
        print(json.dumps(study.plan(), indent=2))


if __name__ == "__main__":
    main()
