"""Profile one NumPy model with cProfile.

    python -m benchmarks.profile decision_tree --rows 100000
    snakeviz benchmarks/profile_decision_tree.prof     # interactive view

For Rust:  cd rust_impl && cargo flamegraph --bin ml_bench -- --only decision_tree
"""
import argparse
import cProfile
import pstats

from benchmarks.run_all import SCALING_KIND, scaling_data
from common.config import ROOT, load_config
from common.registry import build


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=list(SCALING_KIND))
    p.add_argument("--rows", type=int, default=100_000)
    p.add_argument("--version", default="numpy")
    p.add_argument("--top", type=int, default=15)
    args = p.parse_args(argv)

    cfg = load_config()
    X_tr, y_tr, _, _ = scaling_data(SCALING_KIND[args.model], args.rows, cfg)
    model = build(args.model, args.version)
    out = ROOT / "benchmarks" / f"profile_{args.model}.prof"
    prof = cProfile.Profile()
    prof.enable()
    model.fit(X_tr, y_tr)
    prof.disable()
    prof.dump_stats(out)
    pstats.Stats(prof).sort_stats("tottime").print_stats(args.top)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
