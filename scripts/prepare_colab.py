"""Build the pinned Colab upload from a clean checkout. Requires Python 3.11+ only."""

import hashlib
import io
import json
import re
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]


def build():
    """Read the fixed file list, never local runs, Git state or machine-specific metadata."""
    names = (ROOT / "notebooks/colab-inputs.txt").read_text(encoding="utf-8").splitlines()
    if not names or names != sorted(set(names)):
        raise ValueError("Expected a sorted list of unique study inputs")
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_STORED) as archive:
        for name in names:
            path = ROOT / name
            if (
                (
                    not name.startswith(("src/stridecheck/", "scripts/", "results/"))
                    and name not in ("pyproject.toml", "LICENSE")
                )
                or path.resolve() != path
                or not path.is_file()
            ):
                raise ValueError(f"Unexpected or missing study input {name!r}")
            member = ZipInfo("stridecheck/" + name, date_time=(2000, 1, 1, 0, 0, 0))
            member.create_system = 3
            member.external_attr = 0o100644 << 16
            member.compress_type = ZIP_STORED
            archive.writestr(member, path.read_bytes())
    return buffer.getvalue()


def main():
    notebook = json.loads((ROOT / "notebooks/Colab_Study.ipynb").read_bytes())
    code = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
    pins = re.findall(r'^SOURCE = "([0-9a-f]{64})"$', code, flags=re.MULTILINE)
    blob = build()
    digest = hashlib.sha256(blob).hexdigest()
    if pins != [digest]:
        raise ValueError(
            f"Upload digest {digest} differs from the notebook pin. "
            "Use a clean checkout from one revision and preserve line endings."
        )
    folder = ROOT / "runs"
    if folder.is_symlink():
        raise ValueError("Use a checkout with a local runs directory")
    folder.mkdir(exist_ok=True)
    target = folder / "StrideCheck-Study.zip"
    if target.is_symlink():
        raise ValueError("Refusing a linked archive")
    try:
        with target.open("xb") as output:
            output.write(blob)
    except FileExistsError:
        if not target.is_file() or target.read_bytes() != blob:
            raise FileExistsError(
                "Keep the existing archive and build in a clean checkout"
            ) from None
    print(f"Upload only {target.relative_to(ROOT).as_posix()} ({len(blob):,} bytes)")
    print("SHA-256", digest)


if __name__ == "__main__":
    main()
