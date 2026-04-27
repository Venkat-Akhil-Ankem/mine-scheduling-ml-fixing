"""
mip_model.py
------------
Builds and solves the CPIT (Constrained Pit with production scheduling) MIP
using Gurobi.

Mathematical formulation (CPIT):
---------------------------------
Sets:
    B       = set of blocks
    T       = set of time periods  {1, ..., |T|}
    R       = set of resources

Variables:
    x[b,t] in {0,1}   = 1 if block b is mined in period t

Objective:
    max  sum_{b in B} sum_{t in T}  profit[b][t] * x[b,t]

Constraints:
    (1) Precedence:  sum_{t'<=t} x[b',t'] >= sum_{t'<=t} x[b,t']
                     for all (b',b) in Precedence, all t

    (2) Extraction:  sum_{t in T} x[b,t] <= 1   for all b in B

    (3) Capacity:    lb[r,t] <= sum_{b} coeff[r,b] * x[b,t] <= ub[r,t]
                     for all r in R, t in T

Reference:
    Espinoza et al. (2013), MineLib, Annals of Operations Research.

Usage:
    from solver.parser import MineLibParser
    from solver.mip_model import CpitModel

    inst = MineLibParser("data/raw/newman").parse()

    # Vanilla solve (no ML fixing)
    model = CpitModel(inst)
    result = model.solve(time_limit=300)

    # Solve with ML-predicted variable fixing
    model_fixed = CpitModel(inst)
    result_fixed = model_fixed.solve(time_limit=300, fix_vars=predictions)
"""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

try:
    import gurobipy as gp
    from gurobipy import GRB
    GUROBI_AVAILABLE = True
except ImportError:
    GUROBI_AVAILABLE = False
    print("[WARNING] gurobipy not found. MIP model cannot be built.")

from solver.parser import MineInstance


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class SolveResult:
    """Stores the outcome of a single Gurobi solve."""
    status: str                   # "OPTIMAL", "FEASIBLE", "INFEASIBLE", etc.
    obj_value: float = 0.0        # Best objective value found
    obj_bound: float = 0.0        # Best dual (LP) bound
    mip_gap: float = 1.0          # (bound - obj) / |obj|
    solve_time: float = 0.0       # Wall-clock seconds

    # Per-block assignment: solution[b] = period t (1-indexed), or 0 if not mined
    solution: Dict[int, int] = field(default_factory=dict)

    # Raw x[b,t] values (fractional for LP relaxation)
    x_values: Dict[Tuple[int, int], float] = field(default_factory=dict)

    n_vars: int = 0
    n_constrs: int = 0
    n_vars_fixed: int = 0         # How many variables were fixed by ML


# ---------------------------------------------------------------------------
# CPIT MIP Model
# ---------------------------------------------------------------------------

class CpitModel:
    """
    Builds the CPIT MIP model using Gurobi.

    Parameters
    ----------
    inst : MineInstance
        Parsed mine instance from MineLibParser.
    """

    def __init__(self, inst: MineInstance):
        if not GUROBI_AVAILABLE:
            raise RuntimeError("gurobipy is not installed.")
        self.inst = inst
        self.model: Optional[gp.Model] = None
        self.x: Dict[Tuple[int, int], gp.Var] = {}

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build(self, relax: bool = False):
        """
        Construct the Gurobi model.

        Parameters
        ----------
        relax : bool
            If True, solve the LP relaxation (continuous variables).
            Used for warm-starting and feature generation.
        """
        inst = self.inst
        T = list(range(1, inst.n_periods + 1))
        B = list(inst.blocks.keys())

        m = gp.Model(f"CPIT_{inst.instance_name}")
        m.setParam("OutputFlag", 0)  # suppress Gurobi banner by default

        vtype = GRB.CONTINUOUS if relax else GRB.BINARY

        # ------------------------------------------------------------------
        # Variables: x[b, t]
        # ------------------------------------------------------------------
        self.x = {}
        for b in B:
            for t in T:
                self.x[b, t] = m.addVar(
                    vtype=vtype,
                    lb=0.0, ub=1.0,
                    name=f"x_{b}_{t}",
                    obj=inst.profits.get(b, [0.0] * inst.n_periods)[t - 1],
                )

        m.ModelSense = GRB.MAXIMIZE
        m.update()

        # ------------------------------------------------------------------
        # Constraint (2): each block extracted at most once
        # ------------------------------------------------------------------
        for b in B:
            m.addConstr(
                gp.quicksum(self.x[b, t] for t in T) <= 1,
                name=f"extract_{b}",
            )

        # ------------------------------------------------------------------
        # Constraint (1): precedence (cumulative form)
        #   For all (pred -> b) and all t:
        #   sum_{t'<=t} x[pred, t'] >= sum_{t'<=t} x[b, t']
        # ------------------------------------------------------------------
        for b in B:
            for pred in inst.predecessors.get(b, []):
                for t in T:
                    m.addConstr(
                        gp.quicksum(self.x[pred, tt] for tt in range(1, t + 1))
                        >= gp.quicksum(self.x[b, tt] for tt in range(1, t + 1)),
                        name=f"prec_{pred}_{b}_{t}",
                    )

        # ------------------------------------------------------------------
        # Constraint (3): resource capacity per period
        # ------------------------------------------------------------------
        for r in range(1, inst.n_resources + 1):
            for t in T:
                bounds = inst.resource_bounds.get(r, {}).get(t, None)
                if bounds is None:
                    continue
                lb, ub = bounds
                expr = gp.quicksum(
                    inst.resource_coeff.get(r, {}).get(b, 0.0) * self.x[b, t]
                    for b in B
                )
                if lb > 0:
                    m.addConstr(expr >= lb, name=f"res_lb_{r}_{t}")
                m.addConstr(expr <= ub, name=f"res_ub_{r}_{t}")

        self.model = m
        return self

    # ------------------------------------------------------------------
    # Solve
    # ------------------------------------------------------------------

    def solve(
        self,
        time_limit: float = 300.0,
        mip_gap: float = 0.01,
        verbose: bool = False,
        fix_vars: Optional[Dict[Tuple[int, int], int]] = None,
    ) -> SolveResult:
        """
        Solve the MIP (or LP if built with relax=True).

        Parameters
        ----------
        time_limit : float
            Gurobi time limit in seconds.
        mip_gap : float
            Target relative MIP gap (default 1%).
        verbose : bool
            Print Gurobi log.
        fix_vars : dict, optional
            ML predictions: {(b, t): 1} means fix x[b,t] = 1,
                            {(b, t): 0} means fix x[b,t] = 0.
            Variables not in fix_vars are left free.

        Returns
        -------
        SolveResult
        """
        if self.model is None:
            self.build()

        m = self.model
        m.setParam("TimeLimit", time_limit)
        m.setParam("MIPGap", mip_gap)
        m.setParam("OutputFlag", int(verbose))

        n_fixed = 0
        fixed_vars = []

        # Apply ML variable fixing
        if fix_vars:
            for (b, t), val in fix_vars.items():
                if (b, t) in self.x:
                    var = self.x[b, t]
                    if val == 1:
                        var.lb = 1.0
                        var.ub = 1.0
                    else:
                        var.lb = 0.0
                        var.ub = 0.0
                    fixed_vars.append((b, t, val))
                    n_fixed += 1

        m.update()

        # Solve
        t0 = time.perf_counter()
        m.optimize()
        elapsed = time.perf_counter() - t0

        # Unfix variables for future re-use
        for (b, t, _) in fixed_vars:
            self.x[b, t].lb = 0.0
            self.x[b, t].ub = 1.0

        # Build result
        result = SolveResult(
            status=self._status_str(m.Status),
            solve_time=elapsed,
            n_vars=m.NumVars,
            n_constrs=m.NumConstrs,
            n_vars_fixed=n_fixed,
        )

        if m.Status in (GRB.OPTIMAL, GRB.TIME_LIMIT, GRB.SUBOPTIMAL):
            try:
                result.obj_value = m.ObjVal
                result.obj_bound = m.ObjBound
                result.mip_gap = m.MIPGap
            except AttributeError:
                pass

            # Extract solution
            T_list = list(range(1, self.inst.n_periods + 1))
            for b in self.inst.blocks:
                for t in T_list:
                    val = self.x[b, t].X
                    result.x_values[b, t] = val
                    if val > 0.5:
                        result.solution[b] = t

        return result

    # ------------------------------------------------------------------
    # LP Relaxation (for feature generation)
    # ------------------------------------------------------------------

    def solve_lp(self, time_limit: float = 120.0) -> SolveResult:
        """
        Solve the LP relaxation of the model.
        Returns fractional x[b,t] values useful as ML features.
        """
        self.build(relax=True)
        return self.solve(time_limit=time_limit, verbose=False)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _status_str(status_code: int) -> str:
        mapping = {
            1: "LOADED",
            2: "OPTIMAL",
            3: "INFEASIBLE",
            4: "INF_OR_UNBD",
            5: "UNBOUNDED",
            6: "CUTOFF",
            7: "ITERATION_LIMIT",
            8: "NODE_LIMIT",
            9: "TIME_LIMIT",
            10: "SOLUTION_LIMIT",
            11: "INTERRUPTED",
            12: "NUMERIC",
            13: "SUBOPTIMAL",
            14: "INPROGRESS",
            15: "USER_OBJ_LIMIT",
        }
        return mapping.get(status_code, f"UNKNOWN_{status_code}")

    def print_solution_summary(self, result: SolveResult):
        """Pretty-print a solve result."""
        print(f"\n{'='*50}")
        print(f"  CPIT Solve Summary — {self.inst.instance_name}")
        print(f"{'='*50}")
        print(f"  Status      : {result.status}")
        print(f"  Objective   : {result.obj_value:,.2f}")
        print(f"  Bound       : {result.obj_bound:,.2f}")
        print(f"  MIP Gap     : {result.mip_gap*100:.2f}%")
        print(f"  Solve time  : {result.solve_time:.2f}s")
        print(f"  Vars fixed  : {result.n_vars_fixed}")
        print(f"  Blocks mined: {len(result.solution)}/{self.inst.n_blocks}")

        if result.solution:
            period_counts = {}
            for b, t in result.solution.items():
                period_counts[t] = period_counts.get(t, 0) + 1
            print(f"  Schedule    :")
            for t in sorted(period_counts):
                print(f"    Period {t:2d}: {period_counts[t]} blocks")
        print(f"{'='*50}\n")


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    from solver.parser import MineLibParser

    base = sys.argv[1] if len(sys.argv) > 1 else "data/raw/newman"
    inst = MineLibParser(base).parse()

    model = CpitModel(inst)
    model.build()
    result = model.solve(time_limit=120, verbose=True)
    model.print_solution_summary(result)
