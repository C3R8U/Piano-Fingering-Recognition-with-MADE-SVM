"""Statistical utilities for evaluating runs and grouped predictions."""

import csv

import numpy as np


def write_table(path, rows, fields=None):
    """Write rows using a stable column order. Empty tables need explicit fields."""
    column_order = tuple(rows[0]) if fields is None else fields
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=column_order)
        writer.writeheader()
        writer.writerows(rows)


def holm_adjust(p_values):
    """Adjust a family of tests while preserving the original test order."""
    p_values = np.asarray(p_values, dtype=float)
    if p_values.ndim != 1 or not np.all(np.isfinite(p_values)) or np.any((p_values < 0) | (p_values > 1)):
        raise ValueError("Expected a one-dimensional sequence of finite p-values in [0, 1].")
    order = np.argsort(p_values, kind="stable")
    factors = len(p_values) - np.arange(len(p_values))
    adjusted = np.empty_like(p_values)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p_values[order] * factors))
    return adjusted
