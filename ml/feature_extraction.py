"""
feature_extraction.py
----------------------
Extracts per-block features from the mine instance and LP relaxation,
and constructs the training dataset for the variable-fixing classifier.

Features per block (b):
    Spatial:
        - x, y, z coordinates (normalised)
        - depth proxy: max_z - z
    Economic:
        - max profit across periods
        - mean profit across periods
        - profit variance across periods
        - best period (argmax profit)
        - tonnage
    Graph / precedence:
        - number of predecessors
        - number of successors
        - number of blocks that depend on b (transitively) — graph depth
    LP relaxation:
        - LP x[b, t] value for each period t
        - LP fractional period (sum_{t} t * x[b,t])  — "LP preferred period"
        - LP total extraction value (sum_t x[b,t])
        - integrality indicator: is LP value nearly 0 or 1?

Labels:
    y[b] = period t* in {1,...,T} where x[b,t*]=1 in the MIP optimal solution,
           or 0 if block b is not mined.

    For binary classification (mined vs. not-mined):
        y_binary[b] = 1 if block b is mined, 0 otherwise.

    For period prediction (multi-class):
        y_period[b] = t* (0 means not mined)

Usage:
    from ml.feature_extraction import FeatureExtractor
    extractor = FeatureExtractor(inst, lp_result, mip_result)
    df = extractor.build_dataframe()
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple

from solver.parser import MineInstance
from solver.mip_model import SolveResult


class FeatureExtractor:
    """
    Builds a feature matrix and label vector from a solved instance.

    Parameters
    ----------
    inst : MineInstance
        Parsed mine instance.
    lp_result : SolveResult
        Result of solving the LP relaxation (for LP-based features).
    mip_result : SolveResult, optional
        Result of solving the MIP to optimality (provides ground-truth labels).
        If None, no labels are generated (inference mode).
    """

    def __init__(
        self,
        inst: MineInstance,
        lp_result: SolveResult,
        mip_result: Optional[SolveResult] = None,
    ):
        self.inst = inst
        self.lp_result = lp_result
        self.mip_result = mip_result
        self._blocks = list(inst.blocks.keys())
        self._T = list(range(1, inst.n_periods + 1))

        # Cached graph depth (successors transitively)
        self._successor_depth: Optional[Dict[int, int]] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_dataframe(self) -> pd.DataFrame:
        """
        Build and return a DataFrame with one row per block.

        Columns:
            block_id, [features...], y_mined, y_period
        """
        print("[Features] Building feature matrix...")
        rows = []
        for b in self._blocks:
            row = {"block_id": b}
            row.update(self._spatial_features(b))
            row.update(self._economic_features(b))
            row.update(self._graph_features(b))
            row.update(self._lp_features(b))
            if self.mip_result is not None:
                row.update(self._labels(b))
            rows.append(row)

        df = pd.DataFrame(rows)
        print(f"[Features] Built {len(df)} rows x {len(df.columns)} columns")
        return df

    def feature_columns(self) -> list:
        """Return list of feature column names (excluding block_id and labels)."""
        df = self.build_dataframe()
        exclude = {"block_id", "y_mined", "y_period"}
        return [c for c in df.columns if c not in exclude]

    # ------------------------------------------------------------------
    # Feature groups
    # ------------------------------------------------------------------

    def _spatial_features(self, b: int) -> dict:
        inst = self.inst
        block = inst.blocks[b]

        # Normalise coordinates to [0, 1] across dataset
        all_x = [inst.blocks[bid].x for bid in inst.blocks]
        all_y = [inst.blocks[bid].y for bid in inst.blocks]
        all_z = [inst.blocks[bid].z for bid in inst.blocks]

        x_norm = (block.x - min(all_x)) / (max(all_x) - min(all_x) + 1e-9)
        y_norm = (block.y - min(all_y)) / (max(all_y) - min(all_y) + 1e-9)
        z_norm = (block.z - min(all_z)) / (max(all_z) - min(all_z) + 1e-9)
        depth = max(all_z) - block.z  # higher z = closer to surface

        return {
            "x_norm": x_norm,
            "y_norm": y_norm,
            "z_norm": z_norm,
            "depth": depth,
        }

    def _economic_features(self, b: int) -> dict:
        inst = self.inst
        profits = inst.profits.get(b, [0.0] * inst.n_periods)
        profits_arr = np.array(profits)

        tonnage = inst.blocks[b].tonnage
        max_p = float(np.max(profits_arr))
        mean_p = float(np.mean(profits_arr))
        var_p = float(np.var(profits_arr))
        best_t = int(np.argmax(profits_arr)) + 1  # 1-indexed

        # Undiscounted profit from block attributes (if available)
        raw_attr = inst.blocks[b].attributes
        grade = raw_attr.get("attr_0", 0.0)  # typically ore grade

        return {
            "profit_max": max_p,
            "profit_mean": mean_p,
            "profit_var": var_p,
            "profit_best_period": best_t,
            "tonnage": tonnage,
            "grade_attr0": grade,
        }

    def _graph_features(self, b: int) -> dict:
        inst = self.inst
        n_pred = len(inst.predecessors.get(b, []))
        n_succ = len(inst.successors.get(b, []))
        depth = self._get_successor_depth(b)

        return {
            "n_predecessors": n_pred,
            "n_successors": n_succ,
            "successor_depth": depth,
        }

    def _lp_features(self, b: int) -> dict:
        lp = self.lp_result
        T = self._T
        features = {}

        # LP value for each period
        lp_vals = [lp.x_values.get((b, t), 0.0) for t in T]
        for t in T:
            features[f"lp_x_t{t}"] = lp_vals[t - 1]

        # Aggregate LP features
        lp_arr = np.array(lp_vals)
        total_lp = float(lp_arr.sum())
        lp_preferred_period = float(np.dot(lp_arr, T)) / (total_lp + 1e-9)

        # Integrality: how close is the LP solution to {0, 1}?
        integrality = float(np.mean(np.minimum(lp_arr, 1.0 - lp_arr)))

        features["lp_total"] = total_lp
        features["lp_preferred_period"] = lp_preferred_period
        features["lp_integrality"] = integrality  # 0 = integral, 0.5 = maximally frac

        return features

    def _labels(self, b: int) -> dict:
        """Ground-truth labels from the MIP solution."""
        mip = self.mip_result
        period = mip.solution.get(b, 0)
        return {
            "y_mined": 1 if period > 0 else 0,
            "y_period": period,  # 0 = not mined
        }

    # ------------------------------------------------------------------
    # Graph utilities
    # ------------------------------------------------------------------

    def _get_successor_depth(self, b: int) -> int:
        """
        BFS depth: how many levels of successors does block b have?
        This measures how "bottleneck" a block is in the precedence graph.
        """
        if self._successor_depth is None:
            self._compute_all_successor_depths()
        return self._successor_depth.get(b, 0)

    def _compute_all_successor_depths(self):
        """Pre-compute BFS depth for all blocks (bottom-up topological)."""
        inst = self.inst
        depth = {b: 0 for b in inst.blocks}

        # Iterative BFS from blocks with no successors
        from collections import deque
        in_degree = {b: len(inst.successors.get(b, [])) for b in inst.blocks}
        queue = deque([b for b in inst.blocks if in_degree[b] == 0])

        while queue:
            b = queue.popleft()
            for pred in inst.predecessors.get(b, []):
                depth[pred] = max(depth[pred], depth[b] + 1)
                in_degree[pred] -= 1
                if in_degree[pred] == 0:
                    queue.append(pred)

        self._successor_depth = depth


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def build_training_data(
    inst: MineInstance,
    lp_result: SolveResult,
    mip_result: SolveResult,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Build feature matrix X and label vectors y_mined, y_period.

    Returns
    -------
    df : pd.DataFrame
        Full dataframe (useful for inspection).
    X : np.ndarray  shape (n_blocks, n_features)
    y_mined : np.ndarray  shape (n_blocks,)  — binary: mined or not
    y_period : np.ndarray  shape (n_blocks,)  — period 0..T (0 = not mined)
    """
    extractor = FeatureExtractor(inst, lp_result, mip_result)
    df = extractor.build_dataframe()

    feature_cols = extractor.feature_columns()
    X = df[feature_cols].values.astype(np.float32)
    y_mined = df["y_mined"].values.astype(np.int32)
    y_period = df["y_period"].values.astype(np.int32)

    return df, X, y_mined, y_period


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    from solver.parser import MineLibParser
    from solver.mip_model import CpitModel

    base = sys.argv[1] if len(sys.argv) > 1 else "data/raw/newman"
    inst = MineLibParser(base).parse()

    # Solve LP relaxation for features
    print("\n--- Solving LP relaxation ---")
    lp_model = CpitModel(inst)
    lp_result = lp_model.solve_lp(time_limit=120)
    print(f"LP Obj = {lp_result.obj_value:,.2f}  |  time = {lp_result.solve_time:.2f}s")

    # Solve MIP for labels
    print("\n--- Solving MIP ---")
    mip_model = CpitModel(inst)
    mip_model.build()
    mip_result = mip_model.solve(time_limit=300, verbose=False)
    print(f"MIP Obj = {mip_result.obj_value:,.2f}  |  time = {mip_result.solve_time:.2f}s")

    # Build features
    df, X, y_mined, y_period = build_training_data(inst, lp_result, mip_result)
    print(f"\nFeature matrix: {X.shape}")
    print(f"Mined blocks  : {y_mined.sum()} / {len(y_mined)}")
    print(f"\nFeature columns:\n{[c for c in df.columns if c not in ['block_id','y_mined','y_period']]}")
    print(f"\nSample rows:\n{df.head(3).to_string()}")
