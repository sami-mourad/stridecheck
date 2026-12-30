"""Copy one trusted Colab pass into a fresh private directory and verify every byte."""

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


def select(source, name):
    if source.is_file():
        return source
    if not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
        raise ValueError("Invalid notebook name")
    choices = [
        (int(match[1]), p)
        for p in source.glob(name + "-*.zip")
        if (match := re.fullmatch(re.escape(name) + r"-(\d+)\.zip", p.name)) and p.is_file()
    ]
    if not choices:
        raise FileNotFoundError(
            f"No {name}-<timestamp>.zip here. Specify the actual downloaded file."
        )
    return max(choices)[1]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unpack(archive, destination, *, bundle=None, expected=None):
    """The ledger checks corruption. Compare the separately printed SHA to confirm identity."""
    actual = sha(archive)
    if expected and actual != expected:
        raise ValueError("ZIP digest differs from the notebook output")
    print("Archive", archive, "SHA256", actual)
    with ZipFile(archive) as z:
        names = z.namelist()
        if len(names) != len(set(names)) or not {"SHA256SUMS", "PASS.json", "session.json"} <= set(
            names
        ):
            raise ValueError("Duplicate or missing archive entries")
        sums = {}
        for line in z.read("SHA256SUMS").decode().splitlines():
            h, sep, path = line.partition("  ")
            p = PurePosixPath(path)
            if (
                not re.fullmatch("[0-9a-f]{64}", h)
                or not sep
                or not p.parts
                or p.is_absolute()
                or ".." in p.parts
                or str(p) != path
                or "\\" in path
                or path in sums
            ):
                raise ValueError("Unsafe path or invalid checksum entry")
            sums[path] = h
        if set(sums) != set(names) - {"SHA256SUMS"}:
            raise ValueError("Unexpected files or missing checksums")
        info = json.loads(z.read("PASS.json"))
        session = json.loads(z.read("session.json"))
        if (
            session.get("protocol") != "paired-v1"
            or session["source"] != info["source"]
            or info["status"] not in ("complete", "partial")
            or (bundle and sha(bundle) != info["source"])
            or not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,63}", info["name"])
            or type(info["time_ns"]) is not int
        ):
            raise ValueError("Wrong session, source or pass metadata")
        destination.mkdir(mode=0o700, parents=True, exist_ok=True)
        target = destination / f"{info['name']}-{info['time_ns']}"
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Keep the existing copy in {target}")
        with tempfile.TemporaryDirectory(dir=destination) as tmp:
            for name in names:
                out = Path(tmp) / name
                out.parent.mkdir(parents=True, exist_ok=True)
                with z.open(name) as src, out.open("xb") as f:
                    shutil.copyfileobj(src, f, length=2**20)
                if name != "SHA256SUMS" and sha(out) != sums[name]:
                    raise ValueError(f"Checksum mismatch in {name}")
            # Move only this newly created directory after checking all members.
            Path(tmp).rename(target)
    print("Verified", len(sums), "files in", target)
    print("Pass", info["status"], info["settings"])
    for pattern in (
        "study/m1-ubuntu.json",
        "m2/seed-*/comparison/report.json",
        "m2/seed-*/vs-*.json",
        "recovery/report.json",
        "recovery-vs-native.json",
        "study/receipt/status.json",
        "**/*.mp4",
    ):
        for f in sorted(target.glob(pattern)):
            print("  ", f.relative_to(target))
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path, help="Downloaded ZIP or directory containing named passes")
    p.add_argument(
        "--name",
        default="backends-001",
        help="Newest time-stamped pass for this NAME in a directory",
    )
    p.add_argument("--into", type=Path, default=Path.home() / "stride_returns")
    p.add_argument("--source", type=Path, help="The original source ZIP uploaded to this session")
    p.add_argument("--sha256", help="Optional outer archive digest printed by the notebook")
    args = p.parse_args()
    info = unpack(
        select(args.archive, args.name), args.into, bundle=args.source, expected=args.sha256
    )
    if info["status"] != "complete":
        raise SystemExit("Partial pass preserved. Inspect PASS.json and steps/ before repeating.")


if __name__ == "__main__":
    main()
