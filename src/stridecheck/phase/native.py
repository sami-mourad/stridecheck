"""Native batch integrator. No physics simplification or learned surrogate."""

import copy
import ctypes
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

from ..body import REPEAT
from ..world import KD, KP, LIMITS, REST, _model


@lru_cache
def _library():
    directory = Path(mujoco.__file__).parent
    lib = directory / f"libmujoco.so.{mujoco.__version__}"
    if not lib.exists() or mujoco.__version__ != "3.3.7":
        raise RuntimeError("Native training requires the Linux mujoco 3.3.7 wheel and gcc")
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / "step.so"
        subprocess.run(
            [
                "gcc",
                "-shared",
                "-fPIC",
                "-O3",
                "-ffp-contract=off",
                "-fopenmp",
                f"-I{directory / 'include'}",
                str(Path(__file__).with_name("step.c")),
                str(lib),
                "-o",
                str(so),
            ],
            check=True,
        )
        fun = ctypes.CDLL(str(so)).sc_step
    ptr = np.ctypeslib.ndpointer(np.uintp, 1, flags="C_CONTIGUOUS")
    arr = np.ctypeslib.ndpointer(np.float64, 2, flags="C_CONTIGUOUS")
    fun.argtypes = [ctypes.c_int, ctypes.c_int, ptr, ptr, arr, arr, arr, arr, arr]
    fun.restype = ctypes.c_int
    return fun


class Batch:
    def __init__(self, n, threads=6):
        if not 1 <= n <= 4096 or not 1 <= threads <= 64:
            raise ValueError("Invalid worker shape")
        self.models = [copy.copy(_model(i)) for i in range(3)]
        for m in self.models:
            m.geom_friction[:, 0] = 0.8
            if (
                REPEAT,
                m.nq,
                m.nv,
                m.nu,
                m.site("right_hand").id,
                m.geom("floor").id,
                m.body("right_foot").id,
                m.body("left_foot").id,
            ) != (10, 24, 23, 17, 0, 0, 9, 12):
                raise ValueError("Different biped layout")
        self.work = [mujoco.MjData(self.models[0]) for _ in range(n)]
        self.n = n
        self.threads = threads
        self._m = np.asarray([m._address for m in self.models], np.uintp)
        self._d = np.asarray([d._address for d in self.work], np.uintp)
        self._pd = np.stack([REST, KP, KD, LIMITS]).astype(float)
        self._step = _library()

    def step(self, x, u, p):
        if (
            x.shape != (self.n, 47)
            or u.shape != (self.n, 17)
            or p.shape != (self.n, 3)
            or not np.isfinite(x).all()
            or not np.isfinite(u).all()
            or not np.isfinite(p).all()
            or np.max(np.abs(u)) > 1
            or p[:, 0].min() < 0
            or p[:, 0].max() > 2
            or (p[:, 0] % 1 != 0).any()
        ):
            raise ValueError("Bad native batch")
        out = np.empty((self.n, 59))
        self._step(
            self.n,
            self.threads,
            self._m,
            self._d,
            self._pd,
            *[np.ascontiguousarray(a, dtype=float) for a in (x, u, p)],
            out,
        )
        if not np.isfinite(out).all():
            raise FloatingPointError("Nonfinite transition")
        return out
