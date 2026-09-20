"""
Formula parsing and comparison utilities for evaluation.
"""

import re
from typing import List

import numpy as np


FORMULA_PATTERN = re.compile(r'([A-Z][a-z]*)(\d*)')


def parse_formula_to_counts(formula: str, element_names: List[str]) -> np.ndarray:
    """
    Parse a molecular formula string into per-element counts.

    Args:
        formula: Molecular formula string, e.g. "C6H12O6", "C7H5ClO2".
        element_names: List of element symbols in the desired output order.

    Returns:
        Integer array of shape (len(element_names),). Elements not present in
        ``element_names`` are silently ignored. Missing/empty ``formula``
        returns an all-zero array.
    """
    counts = np.zeros(len(element_names), dtype=np.int64)
    if not formula:
        return counts

    element_to_index = {name: i for i, name in enumerate(element_names)}
    for element, count_str in FORMULA_PATTERN.findall(formula):
        if element in element_to_index:
            count = int(count_str) if count_str else 1
            counts[element_to_index[element]] = count

    return counts


def counts_to_formula(element_names: List[str], counts: np.ndarray) -> str:
    """
    Convert per-element counts back to a canonical formula string.

    Args:
        element_names: List of element symbols.
        counts: Array of element counts (integer-like).

    Returns:
        Formula string, e.g. "C6H12O6". Elements with zero count are omitted.
    """
    parts = []
    for name, count in zip(element_names, np.asarray(counts).flatten()):
        c = int(round(count))
        if c > 0:
            parts.append(f"{name}{c if c > 1 else ''}")
    return ''.join(parts) if parts else ''
