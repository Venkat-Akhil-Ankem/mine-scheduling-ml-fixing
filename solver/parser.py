"""
parser.py
---------
Parses MineLib dataset files (.blocks, .prec, .cpit) for the Newman instance.

MineLib file format reference:
  Espinoza, Goycoolea, Moreno, Newman (2013)
  "MineLib: a library of open pit mining problems"
  Annals of Operations Research, 206(1), 93-114.

File formats (all ASCII, lines starting with '%' are comments,
fields delimited by space, tab, or colon):

  .blocks file  — one line per block:
      block_id  x  y  z  tonnage  [attribute_1 ... attribute_k]

  .prec file    — one line per block:
      block_id  n_predecessors  pred_1  pred_2  ...  pred_n

  .cpit file    — optimization model descriptor:
      nblocks <N>
      nperiods <T>
      nresources <R>
      discount <d>
      block <id> profit_t1 profit_t2 ... profit_tT tonnage
      resource <r> <t> <lb> <ub>
      ...

Usage:
    from solver.parser import MineLibParser
    data = MineLibParser("data/raw/newman").parse()
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class Block:
    """A single mining block with spatial and economic attributes."""
    block_id: int
    x: float
    y: float
    z: float
    tonnage: float
    attributes: Dict[str, float] = field(default_factory=dict)


@dataclass
class MineInstance:
    """Complete parsed mine scheduling instance."""
    # Block data
    blocks: Dict[int, Block] = field(default_factory=dict)

    # Precedence graph: predecessors[b] = list of blocks that must be mined before b
    predecessors: Dict[int, List[int]] = field(default_factory=dict)
    # Successors (derived): successors[b] = list of blocks that depend on b
    successors: Dict[int, List[int]] = field(default_factory=dict)

    # Scheduling parameters
    n_blocks: int = 0
    n_periods: int = 0
    n_resources: int = 0
    discount_rate: float = 0.0

    # profits[b][t] = discounted profit of extracting block b in period t
    profits: Dict[int, List[float]] = field(default_factory=dict)

    # resource bounds: resource_bounds[r][t] = (lb, ub)
    resource_bounds: Dict[int, Dict[int, Tuple[float, float]]] = field(
        default_factory=dict
    )

    # resource coefficients: resource_coeff[r][b] = coefficient (usually tonnage)
    resource_coeff: Dict[int, Dict[int, float]] = field(default_factory=dict)

    # Name / source
    instance_name: str = ""


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

class MineLibParser:
    """
    Parses the three MineLib files for a given instance.

    Parameters
    ----------
    base_path : str
        Path WITHOUT extension, e.g. "data/raw/newman".
        The parser will look for:
            base_path + ".blocks"
            base_path + ".prec"
            base_path + ".cpit"
    """

    def __init__(self, base_path: str):
        self.base_path = base_path
        self.instance_name = os.path.basename(base_path)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse(self) -> MineInstance:
        """Parse all three files and return a MineInstance."""
        inst = MineInstance(instance_name=self.instance_name)

        print(f"[Parser] Parsing instance: {self.instance_name}")
        self._parse_blocks(inst)
        self._parse_prec(inst)
        self._parse_cpit(inst)
        self._build_successors(inst)

        print(f"[Parser] Done.")
        print(f"         Blocks    : {inst.n_blocks}")
        print(f"         Periods   : {inst.n_periods}")
        print(f"         Resources : {inst.n_resources}")
        print(f"         Prec arcs : {sum(len(v) for v in inst.predecessors.values())}")

        return inst

    # ------------------------------------------------------------------
    # Internal parsers
    # ------------------------------------------------------------------

    def _skip(self, line: str) -> bool:
        """Return True if the line should be skipped (comment or empty)."""
        s = line.strip()
        return len(s) == 0 or s.startswith("%")

    def _tokenize(self, line: str) -> List[str]:
        """Split a line on spaces, tabs, and colons."""
        import re
        return re.split(r"[ \t:]+", line.strip())

    def _parse_blocks(self, inst: MineInstance):
        """
        Parse the .blocks file.

        Expected format per line:
            block_id  x  y  z  tonnage  [attr1 attr2 ...]

        The extra attributes vary by instance (e.g. grade, density).
        We store them generically as attr_0, attr_1, ...
        """
        path = self.base_path + ".blocks"
        if not os.path.exists(path):
            raise FileNotFoundError(f"Blocks file not found: {path}")

        with open(path, "r") as f:
            for line in f:
                if self._skip(line):
                    continue
                tokens = self._tokenize(line)
                if len(tokens) < 5:
                    continue  # malformed line

                block_id = int(tokens[0])
                x = float(tokens[1])
                y = float(tokens[2])
                z = float(tokens[3])
                tonnage = float(tokens[4])

                attrs = {}
                for i, val in enumerate(tokens[5:]):
                    try:
                        attrs[f"attr_{i}"] = float(val)
                    except ValueError:
                        pass  # ignore non-numeric extras

                inst.blocks[block_id] = Block(
                    block_id=block_id,
                    x=x, y=y, z=z,
                    tonnage=tonnage,
                    attributes=attrs,
                )

        print(f"[Parser]   .blocks  -> {len(inst.blocks)} blocks loaded")

    def _parse_prec(self, inst: MineInstance):
        """
        Parse the .prec (precedence) file.

        Expected format per line:
            block_id  n_predecessors  pred_1  pred_2  ...  pred_n

        If n_predecessors == 0, no predecessor values follow.
        """
        path = self.base_path + ".prec"
        if not os.path.exists(path):
            raise FileNotFoundError(f"Precedence file not found: {path}")

        with open(path, "r") as f:
            for line in f:
                if self._skip(line):
                    continue
                tokens = self._tokenize(line)
                if len(tokens) < 2:
                    continue

                block_id = int(tokens[0])
                n_preds = int(tokens[1])
                preds = [int(tokens[2 + i]) for i in range(n_preds)]
                inst.predecessors[block_id] = preds

        # Ensure every block has an entry (even if empty)
        for bid in inst.blocks:
            if bid not in inst.predecessors:
                inst.predecessors[bid] = []

        print(f"[Parser]   .prec    -> precedences loaded for {len(inst.predecessors)} blocks")

    def _parse_cpit(self, inst: MineInstance):
        """
        Parse the .cpit file (CPIT problem descriptor).

        Key fields:
            nblocks   <N>
            nperiods  <T>
            nresources <R>
            discount  <d>
            block <id> <profit_1> ... <profit_T> <tonnage_coeff>
            resource <r> <t> <lb> <ub>
        """
        path = self.base_path + ".cpit"
        if not os.path.exists(path):
            raise FileNotFoundError(f"CPIT file not found: {path}")

        with open(path, "r") as f:
            for line in f:
                if self._skip(line):
                    continue
                tokens = self._tokenize(line)
                if not tokens:
                    continue

                keyword = tokens[0].lower()

                if keyword == "nblocks":
                    inst.n_blocks = int(tokens[1])

                elif keyword == "nperiods":
                    inst.n_periods = int(tokens[1])

                elif keyword == "nresources":
                    inst.n_resources = int(tokens[1])
                    # Initialise resource dicts
                    for r in range(1, inst.n_resources + 1):
                        inst.resource_bounds[r] = {}
                        inst.resource_coeff[r] = {}

                elif keyword == "discount":
                    inst.discount_rate = float(tokens[1])

                elif keyword == "block":
                    # Format: block <id> <p_1> ... <p_T> <tonnage_coeff>
                    # The last value is the resource coefficient (tonnage).
                    # There are n_periods profit values followed by 1 tonnage coeff,
                    # but some instances may have n_resources coefficients at the end.
                    # We use n_periods to split safely.
                    block_id = int(tokens[1])
                    values = [float(t) for t in tokens[2:]]

                    # profits: first n_periods values
                    T = inst.n_periods
                    profits = values[:T]
                    # remaining values are resource coefficients (usually 1 per resource)
                    coeff_vals = values[T:]

                    inst.profits[block_id] = profits

                    # Assign resource coefficients
                    for r in range(1, inst.n_resources + 1):
                        idx = r - 1
                        if idx < len(coeff_vals):
                            inst.resource_coeff[r][block_id] = coeff_vals[idx]
                        else:
                            # Fallback: use tonnage from blocks file
                            if block_id in inst.blocks:
                                inst.resource_coeff[r][block_id] = inst.blocks[block_id].tonnage
                            else:
                                inst.resource_coeff[r][block_id] = 1.0

                elif keyword == "resource":
                    # Format: resource <r> <t> <lb> <ub>
                    r = int(tokens[1])
                    t = int(tokens[2])
                    lb = float(tokens[3])
                    ub = float(tokens[4])
                    if r not in inst.resource_bounds:
                        inst.resource_bounds[r] = {}
                    inst.resource_bounds[r][t] = (lb, ub)

        print(f"[Parser]   .cpit    -> {inst.n_blocks} blocks, "
              f"{inst.n_periods} periods, {inst.n_resources} resources")

    def _build_successors(self, inst: MineInstance):
        """Derive the successor list from the predecessor list."""
        for bid in inst.blocks:
            inst.successors[bid] = []
        for bid, preds in inst.predecessors.items():
            for p in preds:
                if p in inst.successors:
                    inst.successors[p].append(bid)
                else:
                    inst.successors[p] = [bid]


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    base = sys.argv[1] if len(sys.argv) > 1 else "data/raw/newman"
    parser = MineLibParser(base)
    inst = parser.parse()

    # Spot-check
    sample_id = list(inst.blocks.keys())[0]
    b = inst.blocks[sample_id]
    print(f"\nSample block {sample_id}: "
          f"xyz=({b.x},{b.y},{b.z}), tonnage={b.tonnage}")
    print(f"Predecessors of block {sample_id}: {inst.predecessors[sample_id]}")
    if sample_id in inst.profits:
        print(f"Profits over {inst.n_periods} periods: {inst.profits[sample_id]}")
