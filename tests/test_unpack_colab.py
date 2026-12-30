"""Return ZIP checks use generated fixtures, with no Google credentials or model loads."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from scripts.unpack_colab import select, sha, unpack


class ColabReturn(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root / "returns"
        self.source = self.root / "source.zip"
        self.source.write_bytes(b"candidate")

    def fixture(self, n, *, bad=False, partial=False, extra=None):
        path = self.root / f"paired-001-{n}.zip"
        info = dict(
            name="paired-001",
            source=sha(self.source),
            time_ns=n,
            settings={},
            status="partial" if partial else "complete",
        )
        blobs = {
            "PASS.json": json.dumps(info).encode(),
            "session.json": json.dumps(dict(protocol="paired-v1", source=info["source"])).encode(),
            "study/movie.mp4": b"movie",
        }
        if extra:
            blobs[extra] = b"extra"
        ledger = "".join(f"{hashlib.sha256(x).hexdigest()}  {p}\n" for p, x in blobs.items())
        if bad:
            blobs["study/movie.mp4"] = b"changed"
        with ZipFile(path, "w") as z:
            for p, x in blobs.items():
                z.writestr(p, x)
            z.writestr("SHA256SUMS", ledger)
        return path

    def test_name_selection_and_idempotence(self):
        self.fixture(2)
        new = self.fixture(12)
        self.assertEqual(select(self.root, "paired-001"), new)
        self.assertEqual(
            unpack(new, self.dest, bundle=self.source, expected=sha(new))["status"], "complete"
        )
        self.assertEqual((self.dest / "paired-001-12/study/movie.mp4").read_bytes(), b"movie")
        with self.assertRaises(FileExistsError):
            unpack(new, self.dest)
        partial = self.fixture(15, partial=True)
        self.assertEqual(unpack(partial, self.dest)["status"], "partial")

    def test_damage_and_wrong_input(self):
        for f in [
            self.fixture(1, bad=True),
            self.fixture(2, extra="../leak"),
            self.fixture(3, extra="/absolute"),
        ]:
            with self.assertRaises(ValueError):
                unpack(f, self.dest)
        valid = self.fixture(4)
        with self.assertRaises(ValueError):
            unpack(valid, self.dest, expected="a" * 64)
        with self.assertRaises(ValueError):
            unpack(valid, self.dest, bundle=valid)
        self.assertFalse(list(self.dest.glob("*")))
        self.assertFalse((self.root / "leak").exists())
