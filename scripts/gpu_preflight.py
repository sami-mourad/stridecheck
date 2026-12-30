"""Check plugin distributions before JAX is imported in the isolated Colab interpreter."""

import sys
from importlib.metadata import distributions
from pathlib import Path

from stridecheck.cli import save


def validate(versions):
    for package in ("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt"):
        if versions.get(package) != "0.6.2":
            raise RuntimeError(f"Expected {package}==0.6.2 in a fresh CUDA 12 environment")
    if any(name.startswith("jax-cuda") and not name.startswith("jax-cuda12-") for name in versions):
        raise RuntimeError("Mixed JAX CUDA plugins. Recreate the isolated environment.")


def main(output):
    versions = {
        d.metadata["Name"].lower().replace("_", "-"): d.version
        for d in distributions()
        if d.metadata["Name"].lower().startswith(("jax", "nvidia", "mujoco", "torch", "numpy"))
    }
    info = {"versions": versions, "python": sys.version.split()[0]}
    save(output, info)
    validate(versions)
    import jax
    import jax.numpy as jnp

    if jax.default_backend() != "gpu":
        raise RuntimeError("No JAX GPU backend")
    result = jax.jit(lambda x: x @ x)(jnp.eye(4)).block_until_ready()
    if float(result[0, 0]) != 1.0:
        raise ArithmeticError("GPU matrix check failed")
    info.update(device=jax.devices()[0].device_kind, backend=jax.default_backend())
    save(output, info)
    print(info)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
