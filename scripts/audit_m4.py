"""Test frame access and optionally verify one trusted M4 directory."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Unused audit directory")
    parser.add_argument("--students", type=Path, help="Optional trusted M4 run")
    args = parser.parse_args()
    os.environ.update(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    from stridecheck.cli import _versions, digest, save
    from stridecheck.m4_audit import architecture, inspect_run

    if args.students and args.output.resolve().is_relative_to(args.students.resolve()):
        parser.error("Keep audit results outside the student's directory")
    report = dict(protocol="history-visibility-v1", architecture=architecture())
    if args.students:
        report["study"] = inspect_run(args.students)
    args.output.mkdir(parents=True, exist_ok=False)
    target = args.output / "history.json"
    save(target, report)
    save(
        args.output / "manifest.json",
        dict(
            history=[
                dict(
                    versions=_versions(),
                    source={
                        p.name: digest(p)
                        for p in (
                            Path(__file__),
                            *(Path(__file__).resolve().parents[1] / "src/stridecheck").glob("*.py"),
                        )
                    },
                )
            ],
            sha256={target.name: digest(target)},
        ),
    )
    for key, record in report["architecture"].items():
        print(
            key,
            record["parameters"],
            "inactive action frames",
            [p["frame"] for p in record["perturbations"] if p["action_max_abs"] == 0],
        )
    print(target)


if __name__ == "__main__":
    main()
