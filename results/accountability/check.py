"""Recount the public M3 measurements without training or third-party packages."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def main():
    from stridecheck.accountability.core import analyze, published

    report, pairs = analyze(published(ROOT))
    print(
        f"M3 · {report['teacher_trials']} teacher trials, {len(pairs)} paired contrasts, "
        f"{report['intervention_pairs']} private input pairs."
    )
    print("Final checkpoint, nominal starts 81–85. Positive differences favour longer survival.")
    for item in report["contrasts"]:
        if item["update"] == report["updates"][-1] and item["condition"] == "nominal":
            print(
                f"{item['contrast']:26} {item['steps']:+6.1f} ticks, "
                f"{item['tracking']:+.4f} m/s RMSE, {item['reach']:+.4f} m hand error."
            )
    print("First public difference in ticks", report["first_public_difference_tick"])
    print(report["scope"], report["reason"])


if __name__ == "__main__":
    main()
