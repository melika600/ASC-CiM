"""Run a hardware-effect sweep.

Usage:
    python scripts/sweep.py --config configs/sweeps/kws_fc_scout.yaml
    python scripts/sweep.py --config configs/sweeps/kws_fc_full.yaml --dry-run

Every point starts from the folded float checkpoint named in the sweep
file (verified by SHA-256), is evaluated without fine-tuning, fine-tuned
hardware-aware and evaluated again on the fixed chip instances. One run
directory per (seed, scheme, point) and a summary run directory with
``summary_<name>.csv`` and ``summary_<name>.md``. ``--dry-run`` lists the
points and the number of runs without running anything.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ascim.data.ad_config import AD_CONFIG_PATH, load_ad_config
from ascim.data.kws_config import KWS_CONFIG_PATH, load_kws_config
from ascim.sweep.checks import RUN_RULES_PATH, load_ad_run_rules, load_run_rules
from ascim.sweep.config import load_sweep_config
from ascim.sweep.runner import run_sweep
from ascim.train.loop import resolve_device
from ascim.utils.config import load_hardware, load_models
from ascim.utils.provenance import DEFAULT_RUNS_ROOT


def main() -> Path | None:
    """Run the sweep; return the summary run directory."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--kws-config", type=Path, default=KWS_CONFIG_PATH)
    parser.add_argument("--ad-config", type=Path, default=AD_CONFIG_PATH,
                        help="data config of 'workload: ad' sweeps")
    parser.add_argument("--run-rules", type=Path, default=RUN_RULES_PATH)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-other-commit", action="store_true",
                        help="resume may reuse runs made by another git commit (listed in the summary)")
    parser.add_argument("--no-resume", action="store_true",
                        help="rerun points that already have a complete identical run")
    args = parser.parse_args()

    hw = load_hardware()
    cfg = load_sweep_config(args.config, hw)
    spec = load_models(hw)[cfg.model]
    print(f"sweep {cfg.name}: {len(cfg.seeds)} seed(s) x {len(cfg.schemes)} scheme(s) x "
          f"{len(cfg.points)} point(s) = {cfg.n_runs} runs, {cfg.finetune_epochs} fine-tune "
          f"epoch(s) each")
    for point in cfg.points:
        print(f"  {point.label}: {cfg.effects(point, hw)}")
    if args.dry_run:
        return None
    data_cfg = (load_ad_config(args.ad_config) if cfg.workload == "ad"
                else load_kws_config(args.kws_config))
    return run_sweep(cfg, hw, spec, data_cfg, load_run_rules(args.run_rules),
                     resolve_device(args.device), args.runs_root, resume=not args.no_resume,
                     allow_other_commit=args.allow_other_commit,
                     ad_rules=load_ad_run_rules(args.run_rules) if cfg.workload == "ad" else None)


if __name__ == "__main__":
    main()
