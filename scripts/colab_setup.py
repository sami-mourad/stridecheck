"""Create a clean Colab worker interpreter without altering the live notebook kernel."""

import os
import subprocess
import sys
import venv
from pathlib import Path


def install(destination):
    if destination.exists():
        raise FileExistsError("Use a new worker directory or a fresh runtime")
    if not (3, 11) <= sys.version_info[:2] <= (3, 13):
        raise RuntimeError("Use Python 3.11 to 3.13")
    env = os.environ.copy()
    for name in ("PYTHONPATH", "PYTHONHOME", "PIP_TARGET", "PIP_USER", "PIP_PREFIX"):
        env.pop(name, None)
    env["PYTHONNOUSERSITE"] = "1"
    venv.EnvBuilder(with_pip=False).create(destination)
    worker = destination / "bin" / "python"
    subprocess.run(
        [sys.executable, "-I", "-m", "pip", "--python", str(worker), "install", "pip"],
        check=True,
        env=env,
    )
    pip = [str(worker), "-I", "-m", "pip"]
    # Torch is used only for the native CPU student. JAX owns the accelerator.
    subprocess.run(
        [*pip, "install", "--index-url", "https://download.pytorch.org/whl/cpu", "torch>=2.5,<3"],
        env=env,
        check=True,
    )
    subprocess.run(
        [*pip, "install", "-e", ".[research,dev,plots]", "jax[cuda12]==0.6.2"], env=env, check=True
    )
    subprocess.run([*pip, "check"], env=env, check=True)


if __name__ == "__main__":
    install(Path(sys.argv[1]))
