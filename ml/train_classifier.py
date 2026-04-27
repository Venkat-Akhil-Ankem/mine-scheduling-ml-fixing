"""
train_classifier.py
--------------------
Trains a classifier to predict which (block, period) binary variables
x[b,t] will be 1 in the optimal MIP solution, then uses those predictions
to fix variables and warm-start Gurobi.

Pipeline:
    1. Parse instance
    2. Solve LP relaxation  → features
    3. Solve MIP to optimality  → labels (ground truth)
    4. Train classifier on features → labels
    5. Save trained model

Two classifiers are trained:
    (a) Binary "mined" classifier:
            Predicts whether block b will be mined at all.
    (b) Period classifier (multi-class):
            Predicts which period t* block b is mined in (given it is mined).

The fixing strategy:
    - For blocks predicted as NOT mined: fix sum_t x[b,t] = 0 (i.e., skip block).
    - For blocks predicted as mined in period t*: optionally fix x[b,t*] = 1.
    - A confidence threshold controls how aggressively we fix.

Usage:
    python -m ml.train_classifier --instance data/raw/newman \\
                                   --time_limit 300 \\
                                   --confidence 0.85 \\
                                   --output ml/models/

    Then see experiments/benchmark.py for comparison runs.
"""

import argparse
import os
import pickle
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.feature_extraction import FeatureExtractor, build_training_data
from solver.mip_model import CpitModel, SolveResult
from solver.parser import MineLibParser, MineInstance


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------

def generate_training_data(
    inst: MineInstance,
    mip_time_limit: float = 300.0,
    lp_time_limit: float = 120.0,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """
    Solve LP + MIP and extract features/labels.

    Returns
    -------
    df, X, y_mined, y_period
    """
    # --- LP relaxation ---
    if verbose:
        print("\n[Train] Step 1/2: Solving LP relaxation for features...")
    lp_model = CpitModel(inst)
    lp_result = lp_model.solve_lp(time_limit=lp_time_limit)
    if verbose:
        print(f"  LP Obj = {lp_result.obj_value:,.2f} | time = {lp_result.solve_time:.2f}s")

    # --- MIP (ground truth) ---
    if verbose:
        print("\n[Train] Step 2/2: Solving MIP for ground-truth labels...")
    mip_model = CpitModel(inst)
    mip_model.build()
    mip_result = mip_model.solve(
        time_limit=mip_time_limit, verbose=verbose, mip_gap=0.005
    )
    if verbose:
        print(f"  MIP Obj = {mip_result.obj_value:,.2f} | "
              f"Gap = {mip_result.mip_gap*100:.2f}% | "
              f"time = {mip_result.solve_time:.2f}s")

    # --- Feature extraction ---
    if verbose:
        print("\n[Train] Extracting features...")
    df, X, y_mined, y_period = build_training_data(inst, lp_result, mip_result)

    return df, X, y_mined, y_period


# ---------------------------------------------------------------------------
# Classifier training
# ---------------------------------------------------------------------------

def train_mined_classifier(
    X: np.ndarray,
    y: np.ndarray,
    model_type: str = "random_forest",
    cv_folds: int = 5,
    verbose: bool = True,
) -> Pipeline:
    """
    Train a binary classifier: is block b mined (1) or not (0)?

    Parameters
    ----------
    X : feature matrix
    y : binary labels (1 = mined)
    model_type : "random_forest" | "gradient_boosting" | "logistic"
    cv_folds : number of cross-validation folds

    Returns
    -------
    Fitted sklearn Pipeline (scaler + classifier)
    """
    if verbose:
        print(f"\n[Train] Training '{model_type}' binary classifier...")
        print(f"  Class balance: {y.mean()*100:.1f}% mined")

    classifiers = {
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            random_state=42,
        ),
        "logistic": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
    }

    clf = classifiers.get(model_type, classifiers["random_forest"])
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])

    # Cross-validation
    if verbose:
        print(f"  Running {cv_folds}-fold cross-validation...")

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipe, X, y, cv=cv, scoring="f1", n_jobs=-1)

    if verbose:
        print(f"  CV F1 scores : {cv_scores.round(3)}")
        print(f"  CV F1 mean   : {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    # Final fit on all data
    pipe.fit(X, y)

    if verbose:
        y_pred = pipe.predict(X)
        print(f"\n  Training accuracy : {accuracy_score(y, y_pred):.3f}")
        print(f"  Training F1       : {f1_score(y, y_pred):.3f}")
        try:
            y_prob = pipe.predict_proba(X)[:, 1]
            print(f"  Training AUC-ROC  : {roc_auc_score(y, y_prob):.3f}")
        except Exception:
            pass

        print(f"\n  Classification Report:\n"
              f"{classification_report(y, y_pred, target_names=['not_mined','mined'])}")

    return pipe


def train_period_classifier(
    X: np.ndarray,
    y_mined: np.ndarray,
    y_period: np.ndarray,
    model_type: str = "random_forest",
    verbose: bool = True,
) -> Optional[Pipeline]:
    """
    Train a multi-class classifier: which period t* is block b mined in?
    Trained only on blocks that ARE mined (y_mined == 1).

    Returns None if there are fewer than 2 classes.
    """
    # Use only mined blocks as training data
    mask = y_mined == 1
    X_mined = X[mask]
    y_t = y_period[mask]

    n_classes = len(np.unique(y_t))
    if verbose:
        print(f"\n[Train] Training period classifier on {mask.sum()} mined blocks "
              f"({n_classes} periods)...")

    if n_classes < 2:
        print("  [SKIP] Only one period present; no period classifier trained.")
        return None

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])

    cv = StratifiedKFold(n_splits=min(5, n_classes), shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipe, X_mined, y_t, cv=cv, scoring="accuracy")

    if verbose:
        print(f"  CV Accuracy mean : {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    pipe.fit(X_mined, y_t)

    if verbose:
        y_pred = pipe.predict(X_mined)
        print(f"  Training accuracy: {accuracy_score(y_t, y_pred):.3f}")

    return pipe


# ---------------------------------------------------------------------------
# Variable fixing strategy
# ---------------------------------------------------------------------------

def generate_fix_vars(
    inst: MineInstance,
    X: np.ndarray,
    block_ids: list,
    mined_clf: Pipeline,
    period_clf: Optional[Pipeline],
    confidence_threshold: float = 0.80,
    fix_zeros: bool = True,
    fix_ones: bool = False,
) -> Dict[Tuple[int, int], int]:
    """
    Use trained classifiers to generate variable fixing decisions.

    Strategy:
        - If P(block b is NOT mined) >= confidence_threshold:
              fix x[b, t] = 0 for all t  (block skipped)
        - If period_clf available and P(block b mined in t*) >= threshold:
              fix x[b, t*] = 1            (optional — use carefully)

    Parameters
    ----------
    inst : MineInstance
    X : feature matrix (n_blocks x n_features)
    block_ids : list of block IDs in same order as X rows
    mined_clf : trained binary classifier
    period_clf : trained period classifier (can be None)
    confidence_threshold : minimum probability to fix a variable
    fix_zeros : fix NOT-mined predictions
    fix_ones : fix mined-in-period predictions (riskier)

    Returns
    -------
    fix_vars : dict {(b, t): 0 or 1}
    """
    fix_vars = {}

    proba_mined = mined_clf.predict_proba(X)  # shape (n, 2): col0=not_mined, col1=mined
    T = list(range(1, inst.n_periods + 1))

    period_proba = None
    if period_clf is not None:
        period_proba = period_clf.predict_proba(X)  # shape (n, n_classes)
        period_classes = period_clf.classes_

    for i, b in enumerate(block_ids):
        p_not_mined = proba_mined[i, 0]
        p_mined = proba_mined[i, 1]

        # Fix to 0: block very unlikely to be mined
        if fix_zeros and p_not_mined >= confidence_threshold:
            for t in T:
                fix_vars[(b, t)] = 0

        # Fix to 1: block very likely mined in period t*
        elif fix_ones and period_proba is not None and p_mined >= confidence_threshold:
            best_period_idx = int(np.argmax(period_proba[i]))
            if period_proba[i, best_period_idx] >= confidence_threshold:
                t_star = int(period_classes[best_period_idx])
                fix_vars[(b, t_star)] = 1

    return fix_vars


# ---------------------------------------------------------------------------
# Save / load model
# ---------------------------------------------------------------------------

def save_models(
    mined_clf: Pipeline,
    period_clf: Optional[Pipeline],
    feature_cols: list,
    output_dir: str,
):
    """Save trained models and metadata to disk."""
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, "mined_clf.pkl"), "wb") as f:
        pickle.dump(mined_clf, f)

    if period_clf is not None:
        with open(os.path.join(output_dir, "period_clf.pkl"), "wb") as f:
            pickle.dump(period_clf, f)

    with open(os.path.join(output_dir, "feature_cols.pkl"), "wb") as f:
        pickle.dump(feature_cols, f)

    print(f"[Train] Models saved to: {output_dir}")


def load_models(model_dir: str):
    """Load trained models from disk."""
    with open(os.path.join(model_dir, "mined_clf.pkl"), "rb") as f:
        mined_clf = pickle.load(f)

    period_clf = None
    p = os.path.join(model_dir, "period_clf.pkl")
    if os.path.exists(p):
        with open(p, "rb") as f:
            period_clf = pickle.load(f)

    with open(os.path.join(model_dir, "feature_cols.pkl"), "rb") as f:
        feature_cols = pickle.load(f)

    return mined_clf, period_clf, feature_cols


# ---------------------------------------------------------------------------
# Feature importance report
# ---------------------------------------------------------------------------

def print_feature_importance(clf: Pipeline, feature_cols: list, top_n: int = 15):
    """Print top features from a Random Forest or GBT pipeline."""
    estimator = clf.named_steps["clf"]
    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
        idx = np.argsort(importances)[::-1]
        print(f"\n[Features] Top {top_n} feature importances:")
        for rank, i in enumerate(idx[:top_n]):
            print(f"  {rank+1:2d}. {feature_cols[i]:<30s} {importances[i]:.4f}")
    else:
        print("[Features] Model does not expose feature importances.")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Train ML classifiers for mine scheduling variable fixing."
    )
    parser.add_argument(
        "--instance", type=str, default="data/raw/newman",
        help="Base path to MineLib instance (without extension)."
    )
    parser.add_argument(
        "--mip_time_limit", type=float, default=300.0,
        help="Gurobi time limit for MIP solve (seconds)."
    )
    parser.add_argument(
        "--lp_time_limit", type=float, default=120.0,
        help="Gurobi time limit for LP solve (seconds)."
    )
    parser.add_argument(
        "--model_type", type=str, default="random_forest",
        choices=["random_forest", "gradient_boosting", "logistic"],
        help="ML model type."
    )
    parser.add_argument(
        "--output", type=str, default="ml/models/",
        help="Directory to save trained models."
    )
    args = parser.parse_args()

    # --- Parse instance ---
    print(f"\n{'='*60}")
    print(f"  ML Variable Fixing — Training Pipeline")
    print(f"  Instance: {args.instance}")
    print(f"{'='*60}")

    inst = MineLibParser(args.instance).parse()

    # --- Generate data ---
    df, X, y_mined, y_period = generate_training_data(
        inst,
        mip_time_limit=args.mip_time_limit,
        lp_time_limit=args.lp_time_limit,
        verbose=True,
    )

    feature_cols = [
        c for c in df.columns if c not in {"block_id", "y_mined", "y_period"}
    ]

    # --- Train classifiers ---
    mined_clf = train_mined_classifier(
        X, y_mined, model_type=args.model_type, verbose=True
    )
    period_clf = train_period_classifier(
        X, y_mined, y_period, model_type=args.model_type, verbose=True
    )

    # --- Feature importance ---
    print_feature_importance(mined_clf, feature_cols)

    # --- Save ---
    save_models(mined_clf, period_clf, feature_cols, args.output)

    print("\n[Done] Training complete.")
    print(f"  Run experiments/benchmark.py to compare solve times.")


if __name__ == "__main__":
    main()
