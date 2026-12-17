"""Cells of the part-3 verdict matrix (protocol `docs/protocol/verdict-matrix-v1.md`).

Per-target verdicts arrive as True, False or "unavailable" (NaN and None also mean unavailable). These functions only
aggregate them into the cell vocabulary; they never turn a missing verdict into a negative one.
"""
from __future__ import annotations

import math

CELLS = ("retained", "lost", "mixed", "unavailable", "not applicable", "not tested", "not done")


def status(value) -> bool | str:
    """True / False, or "unavailable" for a missing verdict."""
    if value is None or (isinstance(value, float) and math.isnan(value)) or value == "unavailable":
        return "unavailable"
    if isinstance(value, str):
        raise ValueError(f"unknown verdict {value!r}")
    return bool(value)


def named_targets(verdicts: dict) -> tuple[str, str]:
    """A claim about named targets: unavailable if any is unavailable; retained if all hold; lost if none; else mixed."""
    states = {target: status(value) for target, value in verdicts.items()}
    detail = "; ".join(f"{t} {'yes' if s is True else 'no' if s is False else s}" for t, s in states.items())
    if any(s == "unavailable" for s in states.values()):
        return "unavailable", detail
    held = [t for t, s in states.items() if s is True]
    if len(held) == len(states):
        return "retained", detail
    if not held:
        return "lost", detail
    return "mixed", detail


def at_least(verdicts, minimum: int) -> tuple[str, str]:
    """A claim about "most" (or "often"): retained if at least `minimum` per-target verdicts hold.

    Unavailable targets are not counted as holding; if the claim could still be decided either way by them, the cell is
    unavailable."""
    states = [status(v) for v in verdicts]
    held = sum(s is True for s in states)
    missing = sum(s == "unavailable" for s in states)
    detail = f"{held} of {len(states)}" + (f" ({missing} unavailable)" if missing else "")
    if held >= minimum:
        return "retained", detail
    if held + missing >= minimum:
        return "unavailable", detail
    return "lost", detail


def random_draws(cells, retained_min: int = 15, sensitive_max: int = 5, draws: int = 20) -> tuple[str, str]:
    """B's frozen reading over the per-draw cells of one claim.

    >= retained_min retained: "retained under random grouping"; <= sensitive_max: "sensitive to this randomization";
    otherwise "unstable across random groupings". Given only when every draw is evaluable; missing draws are never
    dropped from the denominator or counted as losses."""
    cells = list(cells)
    if len(cells) != draws:
        raise ValueError(f"expected {draws} draws, got {len(cells)}")
    unknown = set(cells) - set(CELLS)
    if unknown:
        raise ValueError(f"unknown cells {unknown}")
    retained = sum(c == "retained" for c in cells)
    unavailable = sum(c == "unavailable" for c in cells)
    if unavailable:
        return "unavailable", f"{retained} of {draws} draws retained, {unavailable} unavailable"
    if retained >= retained_min:
        return "retained", f"{retained} of {draws} draws: retained under random grouping"
    if retained <= sensitive_max:
        return "lost", f"{retained} of {draws} draws: sensitive to this randomization"
    return "mixed", f"{retained} of {draws} draws: unstable across random groupings"


def across_representations(h, alternatives: dict) -> str:
    """The frozen stage-1 summary of one verdict over A, C, D (no majority vote)."""
    states = {rep: status(v) for rep, v in alternatives.items()}
    if any(s == "unavailable" for s in states.values()):
        return "unavailable in at least one representation"
    if status(h) is not True:
        return "not an H verdict"
    if all(states.values()):
        return "representation-robust within this capture"
    if not any(states.values()):
        return "representation-dependent"
    return "mixed"
