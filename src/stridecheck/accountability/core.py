"""Pure Python verification and within-reset comparisons for M3."""

import csv
import hashlib
import json
import math
from statistics import fmean


def save(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False, sort_keys=True) + "\n", encoding="utf8"
    )


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


ARMS = ("full", "critic-only", "blind", "amp")
FIELDS = ("friction", "chest_mass", "kp", "kd", "pulse_x", "pulse_y", "delay_ticks", "height")
TICKS = (0, 10, 20, 30, 40)
SEEDS = (81, 82, 83, 84, 85)
CONDITIONS = ("nominal", "straight")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


CONTRASTS = (("full", "blind"), ("full", "critic-only"), ("critic-only", "blind"), ("amp", "full"))
LEVELS = (
    (0.4, 1.2),
    (0.8, 1.2),
    (0.85, 1.15),
    (0.85, 1.15),
    (-1.0, 1.0),
    (-1.0, 1.0),
    (0.0, 2.0),
    (0.7, 0.95),
)


def grid(rows, keys, expected):
    index = {tuple(r[k] for k in keys): r for r in rows}
    require(
        len(index) == len(rows) and index.keys() == set(expected),
        f"Missing, duplicate or extra {keys}",
    )
    return index


def _finite(x):
    return type(x) in (float, int) and math.isfinite(x) and x >= 0


def _history(architecture):
    expected = {
        "archive": (63649, [14], [14, 15]),
        "temporal": (67745, [], []),
        "single": (67745, list(range(15)), list(range(15))),
        "mlp": (55713, list(range(15)), list(range(15))),
    }
    require(architecture.keys() == expected.keys(), "Encoder roster")
    result = {}
    for name, (count, action, latent) in expected.items():
        info = architecture[name]
        require(info["parameters"] == count, "Encoder capacity")
        rows = grid(info["perturbations"], ("frame",), [(i,) for i in range(16)])
        result[name] = dict(parameters=count)
        for key, absent in [("action", action), ("latent", latent)]:
            values = [rows[i,][key + "_max_abs"] for i in range(16)]
            require(all(map(_finite, values)), "Nonfinite encoder response")
            require(
                [i for i, d in enumerate(values) if d == 0] == absent, "Unexpected frame visibility"
            )
            result[name][key + "_inactive"] = absent
    return result


def _visibility(evidence, points, checks):
    visits = grid(
        evidence["interventions"], ("arm", "update"), [(a, u) for a in ARMS for u in points]
    )
    maxima = []
    frozen = {}
    for (arm, u), probe in visits.items():
        require(
            probe["checkpoint"] == checks[arm, u] and probe["log_sd_shape"] == [17],
            "Distribution identity",
        )
        entry = dict(arm=arm, update=u)
        for key in ("mu", "action", "latent", "value"):
            values = probe[key]
            require(len(values) == 8 and all(map(_finite, values)), f"Invalid {key} response")
            peak = max(values)
            forbidden = arm == "blind" or (arm == "critic-only" and key != "value")
            if forbidden:
                require(peak == 0, f"Private input leaked through {arm} {key}")
            else:
                require(peak > 0, f"Inactive {arm} {key} positive control")
            entry[key] = peak
        for branch in ("actor", "critic"):
            data = probe["private_rows"][branch]
            moments, hashes = data["second_moment"], data["row_sha256"]
            require(
                len(moments) == len(hashes) == 8 and all(map(_finite, moments)),
                "Invalid optimizer evidence",
            )
            masked = arm == "blind" or (arm == "critic-only" and branch == "actor")
            for i, field in enumerate(FIELDS):
                if masked or field == "delay_ticks":
                    require(moments[i] == 0, "Unexpected optimizer activity")
                    require(
                        hashes[i] == frozen.setdefault((arm, branch, i), hashes[i]),
                        "Inactive feature weights changed",
                    )
            if not masked:
                require(max(moments) > 0, "No optimizer activity on exposed inputs")
        entry["delay_action"] = probe["action"][6]
        entry["delay_value"] = probe["value"][6]
        maxima.append(entry)
    return maxima


def _fifo(rows):
    pairs = ((0, 1), (0, 2), (1, 2))
    index = grid(
        [dict(r, pair=tuple(r["delay_ticks"])) for r in rows],
        ("seed", "pair"),
        [(s, p) for s in SEEDS for p in pairs],
    )
    first = {}
    for (seed, (a, b)), row in index.items():
        g = row["public_max_abs"]
        require(len(g) == 4 and all(map(_finite, g)), "Invalid public difference")
        tick = next((i for i, x in enumerate(g) if x > 0), None)
        require(tick == a + 1, f"Wrong FIFO visibility for {seed} delays {a} and {b}")
        first[f"{20 * a}v{20 * b}_ms"] = tick
    return first


def _trials(evidence, points):
    access = evidence["access"]
    keys = [(a, u, c) for a in ARMS for u in points for c in CONDITIONS]
    summary = grid(access["points"], ("arm", "update", "condition"), keys)
    data = grid(
        evidence["trials"],
        ("arm", "update", "condition", "seed"),
        [(*k, s) for k in keys for s in SEEDS],
    )
    checks = {}
    starts = {}
    for (a, u, c), record in summary.items():
        require(
            record["steps"] == 384 * u
            and record["gradients"] == 16 * u
            and record["discriminator_steps"] == (u if a == "amp" else 0),
            "Unmatched budget",
        )
        sha = record["checkpoint"]
        require(len(sha) == 64 and sha == checks.setdefault((a, u), sha), "Checkpoint mismatch")
        trials = [data[a, u, c, s] for s in SEEDS]
        for r in trials:
            start = r["start_sha256"]
            key = (c, r["seed"])
            require(len(start) == 64 and start == starts.setdefault(key, start), "Unpaired reset")
            require(r["checkpoint"] == sha, "Unpaired teacher")
            require(
                type(r["steps"]) is int
                and 1 <= r["steps"] <= 250
                and type(r["walking"]) is bool
                and type(r["reached_cap"]) is bool
                and (not r["reached_cap"] or r["steps"] == 250)
                and (not r["walking"] or r["reached_cap"]),
                "Invalid ending",
            )
            require(
                all(_finite(r[k]) for k in ("tracking", "reach", "switches"))
                and math.isfinite(r["progress"]),
                "Invalid score",
            )
        require(
            sum(r["reached_cap"] for r in trials) == record["survivors"]
            and sum(r["walking"] for r in trials) == record["passes"],
            "Endpoint mismatch",
        )
        for k in ("steps", "tracking", "reach", "progress", "switches"):
            v = fmean(r[k] for r in trials)
            require(v == record["mean_ticks" if k == "steps" else k], "Changed teacher metric")
    require(
        len(set(checks.values())) == len(checks) and len(set(starts.values())) == 10,
        "Reused identity",
    )
    return data, checks


def analyze(evidence):
    access = evidence["access"]
    plan = access["plan"]
    points = plan["points"]
    require(
        access["protocol"] == "access-v1"
        and points in ([2], [2, 32, 128, 512])
        and plan["batch"] == 16
        and plan["horizon"] == 24
        and not plan["blind"]
        and not plan["critic_only"]
        and plan["prior_sha256"] is None,
        "Unexpected M3 design",
    )
    require(
        all(access["sensitivity"][k]["parameters"] == 55635 for k in ARMS), "Different PPO capacity"
    )
    trials, checks = _trials(evidence, points)
    pairs = []
    effects = []
    for a, b in CONTRASTS:
        for u in points:
            for c in CONDITIONS:
                effect = dict(contrast=a + " minus " + b, update=u, condition=c)
                for seed in SEEDS:
                    x, y = (trials[arm, u, c, seed] for arm in (a, b))
                    pairs.append(
                        dict(
                            **effect,
                            seed=seed,
                            start_sha256=x["start_sha256"],
                            **{
                                k: x[k] - y[k]
                                for k in (
                                    "steps",
                                    "tracking",
                                    "reach",
                                    "progress",
                                    "switches",
                                    "walking",
                                )
                            },
                        )
                    )
                matched = pairs[-len(SEEDS) :]
                n = sum(r["steps"] > 0 for r in matched)
                ties = sum(r["steps"] == 0 for r in matched)
                effects.append(
                    dict(
                        **effect,
                        longer=n,
                        tied=ties,
                        shorter=len(SEEDS) - n - ties,
                        **{
                            k: fmean(r[k] for r in matched)
                            for k in ("steps", "tracking", "reach", "progress")
                        },
                    )
                )
    report = dict(
        protocol="accountability-v1",
        training_seed=plan["seed"],
        training_backend=plan["backend"],
        updates=points,
        steps_per_arm=points[-1] * 384,
        optimizer_steps_per_arm=points[-1] * 16,
        policy_parameters=55635,
        teacher_trials=len(trials),
        paired_rows=len(pairs),
        hidden_levels={k: list(v) for k, v in zip(FIELDS, LEVELS, strict=True)},
        ticks=list(TICKS),
        intervention_pairs=len(ARMS) * len(points) * len(SEEDS) * len(TICKS) * len(FIELDS),
        response_maxima=_visibility(evidence, points, checks),
        encoders=_history(evidence["architecture"]),
        first_public_difference_tick=_fifo(evidence["fifo"]),
        contrasts=effects,
        scope="software smoke" if points == [2] else "single training seed, development",
        release_qualified=False,
        reason="No three-fit qualification in this information audit",
    )
    return report, pairs


def published(root):
    folder = root / "results/accountability"
    hashes = read(folder / "sha256.json")
    require(
        set(hashes)
        == {"accountability/probes.json", "research/access.json", "research/frames.json"},
        "Input roster",
    )
    for name, sha in hashes.items():
        require(digest(root / "results" / name) == sha, f"Changed public input {name}")
    return dict(
        **read(folder / "probes.json"),
        access=read(root / "results/research/access.json"),
        architecture=read(root / "results/research/frames.json")["architecture"],
    )


def write_report(out, evidence, mode):
    report, pairs = analyze(evidence)
    save(out / "report.json", report)
    with (out / "paired.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    save(out / "evidence.json", evidence)
    paths = ["report.json", "paired.csv", "evidence.json"]
    if mode == "train":
        paths.append("commands.json")
    save(
        out / "manifest.json",
        dict(
            mode=mode,
            history=[dict(protocol=report["protocol"])],
            sha256={k: digest(out / k) for k in paths},
        ),
    )


def verify_output(root):
    """Bind the stored report and every pair to their input rows, even after a rehash."""
    receipt = read(root / "manifest.json")
    mode = receipt["mode"]
    require(mode in ("train", "study", "recount"), "Unknown M3 mode")
    files = {"evidence.json", "report.json", "paired.csv"}
    if mode == "train":
        files.add("commands.json")
    require(receipt["sha256"].keys() == files, "Invalid file list")
    for name in files:
        require(digest(root / name) == receipt["sha256"][name], f"Changed M3 file {name}")
    report, pairs = analyze(read(root / "evidence.json"))
    require(receipt["history"] == [dict(protocol=report["protocol"])], "Protocol mismatch")
    require(read(root / "report.json") == report, "Report differs from inputs")
    with (root / "paired.csv").open(encoding="utf8", newline="") as f:
        saved = list(csv.DictReader(f))
    require(
        saved == [{k: str(v) for k, v in row.items()} for row in pairs], "Paired outcomes changed"
    )
    return report
