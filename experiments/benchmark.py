"""
benchmark.py
------------
Compares Gurobi solve performance with and without ML-guided variable fixing.

Experiment design:
    For each confidence threshold in [0.70, 0.80, 0.85, 0.90, 0.95]:
        1. Vanilla solve: standard Gurobi on CPIT MIP
        2. ML-fixed solve: fix high-confidence variables, then solve
        3. Record: solve_time, obj_value, mip_gap, n_vars_fixed, optimality_loss

Output:
    - Console table
    - experiments/results/benchmark_results.csv
    - experiments/results/benchmark_plot.png

Usage:
    python -m experiments.benchmark \\
        --instance data/raw/newman \\
        --models ml/models/ \\
        --time_limit 300 \\
        --fix_zeros         \\   # fix blocks predicted as not-mined
        --fix_ones               # also fix period predictions (optional)

Note:
    Run ml/train_classifier.py first to generate the trained models.
"""

import argparse
import os
import time
from typing import List, Optional

import numpy as np
import pandas as pd

from ml.feature_extraction import FeatureExtractor
from ml.train_classifier import (
    generate_fix_vars,
    generate_training_data,
    load_models,
    print_feature_importance,
    train_mined_classifier,
    train_period_classifier,
)
from solver.mip_model import CpitModel, SolveResult
from solver.parser import MineLibParser


# ---------------------------------------------------------------------------
# Single benchmark run
# ---------------------------------------------------------------------------

def run_vanilla(inst, time_limit: float, verbose: bool = False) -> SolveResult:
    """Solve CPIT MIP with no ML assistance."""
    model = CpitModel(inst)
    model.build()
    return model.solve(time_limit=time_limit, verbose=verbose)


def run_ml_fixed(
    inst,
    X: np.ndarray,
    block_ids: list,
    mined_clf,
    period_clf,
    feature_cols: list,
    confidence: float,
    time_limit: float,
    fix_zeros: bool = True,
    fix_ones: bool = False,
    verbose: bool = False,
) -> SolveResult:
    """Solve CPIT MIP with ML-predicted variable fixing."""
    fix_vars = generate_fix_vars(
        inst=inst,
        X=X,
        block_ids=block_ids,
        mined_clf=mined_clf,
        period_clf=period_clf,
        confidence_threshold=confidence,
        fix_zeros=fix_zeros,
        fix_ones=fix_ones,
    )

    model = CpitModel(inst)
    model.build()
    return model.solve(
        time_limit=time_limit,
        verbose=verbose,
        fix_vars=fix_vars,
    )


# ---------------------------------------------------------------------------
# Full benchmark suite
# ---------------------------------------------------------------------------

def run_benchmark(
    instance_path: str,
    models_dir: str,
    time_limit: float = 300.0,
    confidence_thresholds: Optional[List[float]] = None,
    fix_zeros: bool = True,
    fix_ones: bool = False,
    verbose: bool = False,
    output_dir: str = "experiments/results",
    retrain: bool = False,
):
    """
    Run the full benchmark experiment.

    Parameters
    ----------
    instance_path : str
        Base path to MineLib instance.
    models_dir : str
        Path to directory with saved ML models (from train_classifier.py).
        If models don't exist or retrain=True, trains them first.
    time_limit : float
        Gurobi time limit per solve (seconds).
    confidence_thresholds : list of floats
        Confidence values to test. Default: [0.70, 0.80, 0.85, 0.90, 0.95].
    fix_zeros : bool
        Fix blocks predicted as not-mined to 0.
    fix_ones : bool
        Additionally fix predicted mined-in-t* to 1.
    verbose : bool
        Show Gurobi output.
    output_dir : str
        Where to save CSV and plot.
    retrain : bool
        Force re-training even if models exist.
    """
    if confidence_thresholds is None:
        confidence_thresholds = [0.70, 0.80, 0.85, 0.90, 0.95]

    os.makedirs(output_dir, exist_ok=True)

    # --- Parse instance ---
    print(f"\n{'='*65}")
    print(f"  BENCHMARK: ML Variable Fixing for Mine Scheduling MIP")
    print(f"  Instance : {instance_path}")
    print(f"  Time limit: {time_limit}s per solve")
    print(f"{'='*65}")

    inst = MineLibParser(instance_path).parse()

    # --- Generate training data (LP + MIP solve) ---
    print("\n[Benchmark] Generating training data (LP + MIP solve)...")
    df, X, y_mined, y_period = generate_training_data(
        inst,
        mip_time_limit=time_limit,
        lp_time_limit=120.0,
        verbose=True,
    )

    feature_cols = [
        c for c in df.columns if c not in {"block_id", "y_mined", "y_period"}
    ]
    block_ids = df["block_id"].tolist()

    # --- Load or train ML models ---
    mined_clf_path = os.path.join(models_dir, "mined_clf.pkl")
    if not retrain and os.path.exists(mined_clf_path):
        print(f"\n[Benchmark] Loading pre-trained models from {models_dir}...")
        mined_clf, period_clf, _ = load_models(models_dir)
    else:
        print("\n[Benchmark] Training ML models...")
        mined_clf = train_mined_classifier(X, y_mined, verbose=True)
        period_clf = train_period_classifier(X, y_mined, y_period, verbose=True)
        from ml.train_classifier import save_models
        save_models(mined_clf, period_clf, feature_cols, models_dir)

    print_feature_importance(mined_clf, feature_cols)

    # --- Vanilla baseline (run once) ---
    print("\n[Benchmark] Running VANILLA baseline solve...")
    t0 = time.perf_counter()
    vanilla_result = run_vanilla(inst, time_limit=time_limit, verbose=verbose)
    t1 = time.perf_counter()
    print(f"  Obj = {vanilla_result.obj_value:,.2f}  |  "
          f"Gap = {vanilla_result.mip_gap*100:.2f}%  |  "
          f"Time = {vanilla_result.solve_time:.2f}s")

    results = []
    results.append({
        "method": "Vanilla Gurobi",
        "confidence": "-",
        "n_fixed": 0,
        "obj_value": vanilla_result.obj_value,
        "obj_bound": vanilla_result.obj_bound,
        "mip_gap_pct": vanilla_result.mip_gap * 100,
        "solve_time_s": vanilla_result.solve_time,
        "speedup": 1.0,
        "optimality_loss_pct": 0.0,
    })

    # --- ML-fixed solves at different confidence levels ---
    for conf in confidence_thresholds:
        print(f"\n[Benchmark] ML-fixed solve at confidence = {conf:.2f}...")
        ml_result = run_ml_fixed(
            inst=inst,
            X=X,
            block_ids=block_ids,
            mined_clf=mined_clf,
            period_clf=period_clf,
            feature_cols=feature_cols,
            confidence=conf,
            time_limit=time_limit,
            fix_zeros=fix_zeros,
            fix_ones=fix_ones,
            verbose=verbose,
        )

        speedup = vanilla_result.solve_time / (ml_result.solve_time + 1e-9)
        opt_loss = 0.0
        if vanilla_result.obj_value > 0:
            opt_loss = max(
                0,
                (vanilla_result.obj_value - ml_result.obj_value) / vanilla_result.obj_value * 100
            )

        print(f"  Obj = {ml_result.obj_value:,.2f}  |  "
              f"Gap = {ml_result.mip_gap*100:.2f}%  |  "
              f"Time = {ml_result.solve_time:.2f}s  |  "
              f"Fixed = {ml_result.n_vars_fixed} vars  |  "
              f"Speedup = {speedup:.2f}x  |  "
              f"Opt loss = {opt_loss:.2f}%")

        results.append({
            "method": f"ML-Fixed (conf={conf:.2f})",
            "confidence": conf,
            "n_fixed": ml_result.n_vars_fixed,
            "obj_value": ml_result.obj_value,
            "obj_bound": ml_result.obj_bound,
            "mip_gap_pct": ml_result.mip_gap * 100,
            "solve_time_s": ml_result.solve_time,
            "speedup": speedup,
            "optimality_loss_pct": opt_loss,
        })

    # --- Results table ---
    results_df = pd.DataFrame(results)
    print(f"\n\n{'='*90}")
    print("  BENCHMARK RESULTS")
    print(f"{'='*90}")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"{'='*90}\n")

    # --- Save CSV ---
    csv_path = os.path.join(output_dir, "benchmark_results.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"[Benchmark] Results saved to: {csv_path}")

    # --- Plot ---
    _plot_results(results_df, output_dir)

    return results_df


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_results(results_df: pd.DataFrame, output_dir: str):
    """Generate comparison plots."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Benchmark] matplotlib not installed; skipping plots.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("ML Variable Fixing vs Vanilla Gurobi — CPIT Mine Scheduling",
                 fontsize=13, fontweight="bold")

    vanilla = results_df[results_df["method"] == "Vanilla Gurobi"].iloc[0]
    ml_df = results_df[results_df["method"] != "Vanilla Gurobi"]

    conf_vals = [float(c) for c in ml_df["confidence"]]
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(conf_vals)))

    # --- Plot 1: Solve Time ---
    ax = axes[0]
    methods = ["Vanilla"] + [f"{c:.2f}" for c in conf_vals]
    times = [vanilla["solve_time_s"]] + list(ml_df["solve_time_s"])
    bar_colors = ["#e74c3c"] + list(colors)
    bars = ax.bar(methods, times, color=bar_colors, edgecolor="black", linewidth=0.5)
    ax.set_title("Solve Time (s)", fontweight="bold")
    ax.set_xlabel("Confidence Threshold")
    ax.set_ylabel("Seconds")
    ax.bar_label(bars, fmt="%.1f", fontsize=8)

    # --- Plot 2: Speedup ---
    ax = axes[1]
    speedups = [1.0] + list(ml_df["speedup"])
    bars = ax.bar(methods, speedups, color=bar_colors, edgecolor="black", linewidth=0.5)
    ax.axhline(y=1.0, color="red", linestyle="--", linewidth=1, label="Baseline")
    ax.set_title("Speedup vs Vanilla", fontweight="bold")
    ax.set_xlabel("Confidence Threshold")
    ax.set_ylabel("Speedup (×)")
    ax.bar_label(bars, fmt="%.2f×", fontsize=8)
    ax.legend(fontsize=8)

    # --- Plot 3: Optimality Loss ---
    ax = axes[2]
    opt_losses = [0.0] + list(ml_df["optimality_loss_pct"])
    bars = ax.bar(methods, opt_losses, color=bar_colors, edgecolor="black", linewidth=0.5)
    ax.set_title("Optimality Loss (%)", fontweight="bold")
    ax.set_xlabel("Confidence Threshold")
    ax.set_ylabel("Objective Loss (%)")
    ax.bar_label(bars, fmt="%.2f%%", fontsize=8)

    plt.tight_layout()
    plot_path = os.path.join(output_dir, "benchmark_plot.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Benchmark] Plot saved to: {plot_path}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Benchmark ML variable fixing for mine scheduling."
    )
    parser.add_argument(
        "--instance", type=str, default="data/raw/newman",
        help="Base path to MineLib instance (without extension)."
    )
    parser.add_argument(
        "--models", type=str, default="ml/models/",
        help="Directory with trained ML models."
    )
    parser.add_argument(
        "--time_limit", type=float, default=300.0,
        help="Gurobi time limit per solve (seconds)."
    )
    parser.add_argument(
        "--fix_zeros", action="store_true", default=True,
        help="Fix variables predicted as not-mined to 0."
    )
    parser.add_argument(
        "--fix_ones", action="store_true", default=False,
        help="Also fix period predictions to 1 (riskier)."
    )
    parser.add_argument(
        "--retrain", action="store_true", default=False,
        help="Force re-training of ML models."
    )
    parser.add_argument(
        "--output", type=str, default="experiments/results",
        help="Directory to save results."
    )
    args = parser.parse_args()

    run_benchmark(
        instance_path=args.instance,
        models_dir=args.models,
        time_limit=args.time_limit,
        fix_zeros=args.fix_zeros,
        fix_ones=args.fix_ones,
        verbose=False,
        output_dir=args.output,
        retrain=args.retrain,
    )


if __name__ == "__main__":
    main()
