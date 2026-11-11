"""Command-line entry point: ``qfraudscan {demo,run,sweep,count}``.

Examples::

    qfraudscan demo                               # blueprint §5 example (T3, T5, T7)
    qfraudscan run configs/stage2_rule.yaml       # one experiment -> results/<name>/
    qfraudscan sweep configs/sweep.yaml           # N = 8..128 x fraud densities
    qfraudscan count configs/stage2_rule.yaml     # quantum counting estimate of M
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import DEMO_CONFIG, load_config


def _out_dir(cfg: dict, override: str | None) -> Path:
    return Path(override) if override else Path(cfg["results_dir"]) / cfg["name"]


def _print_summary(r: dict, out: Path | None):
    ver = r["verification"]
    print(f"\n== {r['name']} ==  N={r['N']}  M={r['M']}  qubits={r['cost']['qubits']}")
    if r["oracle"]["spec_rule"]:
        print(f"rule:     {r['oracle']['spec_rule']}")
    if r["oracle"]["compiled_rule"]:
        print(f"compiled: {r['oracle']['compiled_rule']}")
    print(f"oracle verified: {ver.get('matches') if ver.get('checked') else 'skipped (' + str(ver.get('reason')) + ')'}")
    found = r["find_all"]["found"]
    n = r["n_index"]
    print(f"found {len(found)}/{r['M']}: " + ", ".join(f"T{x + 1}({x:0{n}b})" for x in sorted(found)))
    for line in r["comparison"]["verdict"]:
        print(f"  - {line}")
    if out is not None:
        print(f"results written to {out}")


def cmd_run(args, cfg: dict) -> int:
    out = None if args.no_save else _out_dir(cfg, args.out)
    from .pipeline import run_experiment
    r = run_experiment(cfg, out_dir=out, plots=not args.no_plots, verbose=True)
    _print_summary(r, out)
    ver = r["verification"]
    return 1 if ver.get("checked") and not ver["matches"] else 0


def cmd_sweep(args, cfg: dict) -> int:
    from .pipeline import run_sweep
    out = None if args.no_save else _out_dir(cfg, args.out)
    df = run_sweep(cfg, out_dir=out, verbose=True)
    bad = df[df["oracle_verified"] == False]  # noqa: E712
    if out is not None:
        print(f"sweep written to {out}")
    if len(bad):
        print(f"WARNING: {len(bad)} oracle(s) failed verification")
        return 1
    return 0


def cmd_count(args, cfg: dict) -> int:
    from .pipeline import prepare
    from .quantum.grover import quantum_count
    prep = prepare(cfg)
    res = quantum_count(prep.oracle, t=args.precision, shots=args.shots, seed=int(cfg["seed"]))
    print(f"quantum counting: M ≈ {res['estimate']} (rounded {res['rounded']}), "
          f"{res['controlled_grover_calls']} controlled Grover calls, {res['qubits']} qubits, "
          f"{res['seconds']:.1f}s")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="qfraudscan", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp, needs_config=True):
        if needs_config:
            sp.add_argument("config", help="YAML experiment config")
        sp.add_argument("--out", help="output directory (default: results/<name>)")
        sp.add_argument("--no-save", action="store_true", help="print only, write nothing")
        sp.add_argument("--seed", type=int, help="override the config seed")

    sp = sub.add_parser("demo", help="blueprint §5 example: N=8, T3/T5/T7 marked")
    common(sp, needs_config=False)
    sp.add_argument("--no-plots", action="store_true")
    sp = sub.add_parser("run", help="run one experiment")
    common(sp)
    sp.add_argument("--no-plots", action="store_true")
    common(sub.add_parser("sweep", help="vary N and fraud density (blueprint §11.4)"))
    sp = sub.add_parser("count", help="estimate M with quantum counting")
    common(sp)
    sp.add_argument("--precision", type=int, default=5, help="counting qubits t")
    sp.add_argument("--shots", type=int, default=2048)
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252 (no √, ≈, ²)
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = build_parser().parse_args(argv)
    cfg = load_config(DEMO_CONFIG if args.command == "demo" else args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    handler = {"demo": cmd_run, "run": cmd_run, "sweep": cmd_sweep, "count": cmd_count}[args.command]
    return handler(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
