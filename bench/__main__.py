"""python -m bench {serve,throughput,latency,coldstart,roofline,report} --help

Each run writes <out>/<label>/<name>.json and a .log beside it. `report` turns them into RESULTS.md.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from bench import coldstart, latency, metrics, report, roofline, serve, throughput

MODES = {"serve": serve, "throughput": throughput, "latency": latency, "coldstart": coldstart,
         "roofline": roofline}


def main() -> None:
    parser = argparse.ArgumentParser(prog="bench", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="mode", required=True)
    for name, module in {**MODES, "report": report}.items():
        sub = commands.add_parser(name, help=module.__doc__.splitlines()[0],
                                  formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        sub.add_argument("--out", type=Path, default=Path("results"))
        if name != "report":
            sub.add_argument("--label", default="dev", help="what is being measured, e.g. a stage tag")
            sub.add_argument("--name", default=name, help="what this load is, e.g. serve-shared-prefix")
            sub.add_argument("--seed", type=int, default=0)
        module.add_args(sub)
    args = parser.parse_args()
    if args.mode == "report":
        report.run(args)
        return

    folder = args.out / args.label
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if not getattr(args, "child", False):
        folder.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(folder / f"{args.name}.log", mode="w"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=handlers)
    logging.getLogger("token_tram.engine").setLevel(logging.WARNING)  # preemptions are counted instead

    env = metrics.environment()
    logger = logging.getLogger("bench")
    logger.info("%s %s: commit %s%s", args.label, args.name, env["commit"], " (dirty)" if env["dirty"] else "")
    try:
        result = MODES[args.mode].run(args)
    except Exception:
        logger.exception("%s %s failed", args.label, args.name)
        raise SystemExit(1)
    if result is None:  # the cold start child process
        return
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    metrics.save_json(folder / f"{args.name}.json",
                      {"label": args.label, "name": args.name, **result,
                       "environment": metrics.environment(), "config": config})
    logger.info("summary\n%s", metrics.format_summary(result["summary"]))


if __name__ == "__main__":
    main()
