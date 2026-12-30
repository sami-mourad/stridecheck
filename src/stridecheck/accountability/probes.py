"""M3 measurements that require trusted weights, CPU MuJoCo, Flax and PyTorch."""

import hashlib
import json
from itertools import combinations

import numpy as np

from ..gait import _switches
from ..world import CPUWorld
from .core import ARMS, FIELDS, SEEDS, TICKS, read, require
from .core import LEVELS as PROBE_LEVELS


def fifo_probe():
    """Issue one antisymmetric hip command with all private delay labels withheld."""
    pulse = np.zeros(17)
    pulse[10], pulse[14] = 0.15, -0.15
    pairs = []
    for seed in SEEDS:
        observations = []
        for lag in range(3):
            e = CPUWorld(seed, 0.8, lag, 250, push_scale=0)
            try:
                snapshots = [e.observe()[0]]
                require(e.observe()[1][6] == lag, "Bad private delay label")
                for tick in range(3):
                    issued = pulse if tick == 0 else np.zeros(17)
                    e.step(issued)
                    obs, _ = e.observe()
                    np.testing.assert_array_equal(obs[-17:], issued.astype(np.float32))
                    np.testing.assert_array_equal(e.applied, pulse if lag == tick else np.zeros(17))
                    snapshots.append(obs)
                observations.append(np.array(snapshots))
            finally:
                e.close()
        for a, b in combinations(range(3), 2):
            difference = abs(observations[a] - observations[b]).max(axis=1)
            pairs.append(dict(seed=seed, delay_ticks=[a, b], public_max_abs=difference.tolist()))
    return pairs


def intervention_batch(levels):
    """Identical public states for every teacher, including moving states after the reset."""
    observations = []
    private = []
    for seed in SEEDS:
        e = CPUWorld(seed, 0.8, 0, 250, push_scale=0)
        try:
            for tick in range(TICKS[-1] + 1):
                if tick in TICKS:
                    x, v = e.observe()
                    for i, pair in enumerate(levels):
                        for level in pair:
                            y = v.copy()
                            y[i] = level
                            observations.append(x)
                            private.append(y)
                if tick < TICKS[-1]:
                    e.step(np.zeros(17))
        finally:
            e.close()
    return np.stack(observations), np.stack(private)


def sensitivity(folder, arm, batch):
    """Change one private scalar. Check both parameters of the action distribution."""
    from flax.serialization import msgpack_restore

    from ..teacher import ActorCritic

    payload = msgpack_restore((folder / "teacher.msgpack").read_bytes())
    params = payload["policy"]["params"]
    config = payload["config"]
    mask = (arm == "blind", arm == "critic-only")
    require((config.get("blind", False), config.get("critic_only", False)) == mask, "Mask differs")
    model = ActorCritic(blind=mask[0], critic_only=mask[1])
    mu, log_sd, value, latent = model.apply(params, *batch)
    require(log_sd.shape == (17,) and np.isfinite(log_sd).all(), "Expected action-only log SD")

    def gaps(x):
        y = np.asarray(x).reshape(len(SEEDS) * len(TICKS), len(FIELDS), 2, -1)
        return abs(y[:, :, 0] - y[:, :, 1]).max(axis=(0, 2)).tolist()

    # Network sensitivity to an input does not show whether it varied during
    # training. Bind the exact input kernels and Adam second moments as well.
    adam = payload["policy"]["opt_state"]["1"]["0"]
    require(int(adam["count"]) == int(payload["policy"]["step"]), "Optimizer count changed")
    channels = {}
    for name, layer, shape in (("actor", "Dense_1", (8, 32)), ("critic", "Dense_3", (71, 128))):
        w = params["params"][layer]["kernel"]
        nu = adam["nu"]["params"][layer]["kernel"]
        require(
            w.shape == nu.shape == shape
            and np.isfinite(w).all()
            and np.isfinite(nu).all()
            and (nu >= 0).all(),
            "Unexpected private-input kernel",
        )
        channels[name] = dict(
            second_moment=nu[-8:].max(axis=1).tolist(),
            row_sha256=[hashlib.sha256(v.tobytes()).hexdigest() for v in w[-8:]],
        )
    return dict(
        private_rows=channels,
        mu=gaps(mu),
        action=gaps(np.tanh(mu)),
        value=gaps(value),
        latent=gaps(latent),
        log_sd_shape=list(log_sd.shape),
    )


def measure(study, gpu=False):
    from audit_m3 import LEVELS, NAMES, collect

    from ..m4_audit import architecture

    require(NAMES == FIELDS and LEVELS == PROBE_LEVELS, "Changed private feature order or levels")
    access = collect(study, gpu)
    evidence = dict(
        access=access, architecture=architecture(), fifo=fifo_probe(), interventions=[], trials=[]
    )
    batch = intervention_batch(LEVELS)
    for arm in ARMS:
        for u in access["plan"]["points"]:
            folder = study / arm / "fit" / f"u{u:06d}"
            scores = read(study / (arm + "-eval") / (folder.name + ".json"))
            label = dict(arm=arm, update=u, checkpoint=scores["checkpoint"])
            evidence["interventions"].append(dict(**label, **sensitivity(folder, arm, batch)))
            for row in scores["episodes"]:
                if row["policy"] != "teacher":
                    continue
                require(_switches(row["contact_masks"]) == row["switch_ticks"], "Invalid switches")
                require(len(row["contact_masks"]) == row["steps"], "Mismatch in contact trace")
                start = [row[k] for k in ("seed", "command", "target", "params")]
                signature = hashlib.sha256(json.dumps(start, allow_nan=False).encode()).hexdigest()
                evidence["trials"].append(
                    dict(
                        **label,
                        seed=row["seed"],
                        condition=row["condition"],
                        start_sha256=signature,
                        steps=row["steps"],
                        reached_cap=row["truncated"],
                        tracking=row["tracking_rmse"],
                        reach=row["mean_reach_error"],
                        walking=row["walking"],
                        progress=row["progress_m"],
                        switches=row["support_switches"],
                    )
                )
    return evidence
