"""Plan or fit a clean or mixed-delay controller. Use a new output per stage."""

import argparse
from pathlib import Path

from stridecheck.delay.train import POINTS, load, train


def main():
    main_parser = argparse.ArgumentParser(description=__doc__)
    stages = main_parser.add_subparsers(dest="stage", required=True)
    fit = stages.add_parser("fit")
    fit.add_argument("fit", type=Path)
    fit.add_argument("--regime", choices=("clean", "mixed"), default="mixed")
    fit.add_argument("--backend", choices=("native", "mjx"), default="native")
    fit.add_argument("--parity", type=Path, help="Matching MJX gate directory, required for MJX")
    fit.add_argument("--gpu", action="store_true", help="Require the JAX GPU plant")
    fit.add_argument(
        "--mode", choices=("calibrated", "unaware", "nominal", "advance"), default="calibrated"
    )
    fit.add_argument("--seed", choices=(0, 1, 2), type=int, default=0)
    fit.add_argument("--threads", type=int, default=6)
    fit.add_argument(
        "--smoke", action="store_true", help="Two updates only. Excluded from scoring."
    )
    fit.add_argument("--execute", action="store_true")
    scorer = stages.add_parser("score")
    scorer.add_argument("fit", type=Path)
    scorer.add_argument("output", type=Path)
    scorer.add_argument("--workers", type=int, default=2)
    film = stages.add_parser("film")
    film.add_argument("fit", type=Path)
    film.add_argument("score", type=Path)
    film.add_argument("output", type=Path)
    film.add_argument("--seed", type=int, default=83)
    film.add_argument("--delay-ms", choices=(0, 20, 40), type=int, default=40)
    film.add_argument("--controls", action="store_true")
    check = stages.add_parser("verify")
    check.add_argument("fit", type=Path)
    retained = stages.add_parser(
        "retention", help="Clean trace check with three native calibrated fits"
    )
    retained.add_argument("output", type=Path)
    retained.add_argument("fits", nargs=3, type=Path)
    retained.add_argument("--workers", type=int, default=2)
    demo = stages.add_parser(
        "demo", help="Use the earlier seed-0 PPO actor and the known actuator model"
    )
    demo.add_argument("output", type=Path)
    demo.add_argument("--seed", type=int, default=1001)
    demo.add_argument("--film", action="store_true")
    args = main_parser.parse_args()
    if args.stage == "demo":
        from stridecheck.delay.demo import run

        run(args.output, args.seed, args.film)
        return
    if args.stage == "retention":
        from stridecheck.delay.retention import run

        run(args.fits, args.output, args.workers)
        return
    if args.stage == "fit":
        if args.backend == "native" and (args.gpu or args.parity):
            fit.error("Use --backend mjx to request GPU or parity")
        if args.regime == "clean" and args.mode != "calibrated":
            fit.error("Use calibrated mode for the clean training control")
        points = (0, 2) if args.smoke else POINTS
        print(
            args.backend,
            args.mode,
            "training seed",
            args.seed,
            "on",
            "64/0/0" if args.regime == "clean" else "16/16/32",
            "lanes at 0/20/40 ms",
        )
        print(512 * points[-1], "training steps and", 8 * points[-1], "optimizer calls per network")
        print(
            "Forecast steps",
            640 * points[-1]
            if args.regime == "mixed" and args.mode in ("calibrated", "nominal")
            else 0,
            "plus 250 reference ticks and 31,500 linearization steps",
            flush=True,
        )
        if not args.execute:
            print("Preview only. Add --execute to start a fresh fit.")
            return
        train(
            args.fit,
            mode=args.mode,
            regime=args.regime,
            seed=args.seed,
            threads=args.threads,
            points=points,
            backend=args.backend,
            parity=args.parity,
            gpu=args.gpu,
        )
    elif args.stage == "score":
        from stridecheck.delay.evaluate import score

        score(args.fit, args.output, args.workers)
        return
    elif args.stage == "film":
        from stridecheck.delay.film import render

        movie = render(
            args.fit,
            args.score,
            args.output,
            seed=args.seed,
            delay_ms=args.delay_ms,
            controls=args.controls,
        )
        print("Verified frames", movie["frames"])
        return
    cfg, actors = load(args.fit)
    print("Verified", cfg["backend"], cfg["mode"], "at updates", *actors)


if __name__ == "__main__":
    main()
