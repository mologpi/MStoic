"""
Adduct Ion Normalization Utilities
==================================

Handles normalization of fragment tree adduct ion annotations which may contain
small decimal values due to annotation errors. These should be rounded to integers.

Examples:
    "" -> "0" (no adduct)
    "+0.0010" -> "0" (rounds to 0)
    "-0.9964" -> "-H" (rounds to -1)
    "+1.0035" -> "+H" (rounds to +1)
    "+2.0000" -> "+2H" (rounds to +2)
"""

import re
from typing import List, Optional

import numpy as np


def is_decimal_adduct(ion: str) -> bool:
    """
    Check if an ion string looks like a decimal number (annotation artifact).

    Examples that match: "+0.0010", "-0.9964", "0.5", "-1.234"
    Examples that don't match: "+H", "-H", "+Na", "[M+H]+"
    """
    if not ion or not ion.strip():
        return False

    # Strip leading/trailing whitespace and common prefixes
    ion_clean = ion.strip().lstrip('[').rstrip(']').lstrip('M').lstrip('m')

    # Check if it's a simple decimal like "+0.0010" or "-0.9964"
    # Pattern: optional sign, followed by digits, dot, digits
    decimal_pattern = r'^[+-]?\d+\.\d+$'
    return bool(re.match(decimal_pattern, ion_clean))


def normalize_adduct_ion(ion: str) -> str:
    """
    Normalize an adduct ion string.

    Handles:
    - Empty strings -> "0"
    - Decimal annotations (annotation errors) -> rounded to integer notation
    - Already normalized ions -> returned as-is

    Args:
        ion: Raw ion string from fragment tree

    Returns:
        Normalized ion string in standard format:
        - "0" for no adduct
        - "+H", "-H" for +1, -1
        - "+nH", "-nH" for +n, -n
    """
    if not ion or not ion.strip():
        return "0"

    ion_clean = ion.strip()

    # Skip already formatted ions
    if not is_decimal_adduct(ion_clean):
        # Already in a proper format like "+H", "-H", "+Na", etc.
        return ion_clean

    # Parse the decimal value
    try:
        value = float(ion_clean)
    except ValueError:
        # Can't parse, return as-is
        return ion_clean

    # Round to nearest integer
    rounded = round(value)

    # Map small values appropriately
    if rounded == 0:
        return "0"
    elif rounded == 1:
        return "+H"
    elif rounded == -1:
        return "-H"
    elif rounded > 1:
        return f"+{rounded}H"
    else:  # rounded < -1
        return f"{rounded}H"


# Proton mass (¹H) for ion mass correction in Da
PROTON_MASS = 1.00782503223

# Electron mass for radical ions [M]+
ELECTRON_MASS = 0.000548579909

# Mapping from normalized ion strings to mass correction (in Da)
# Positive = gain proton(s), Negative = lose proton(s)
ION_MASS_CORRECTION = {
    '+2H':  2 * PROTON_MASS,
    '+3H':  3 * PROTON_MASS,
    '+4H':  4 * PROTON_MASS,
    '+5H':  5 * PROTON_MASS,
    '+H':   1 * PROTON_MASS,
    '-H':  -1 * PROTON_MASS,
    '0':    0.0,
    '2H':  -2 * PROTON_MASS,
    '3H':  -3 * PROTON_MASS,
    '4H':  -4 * PROTON_MASS,
    '5H':  -5 * PROTON_MASS,
}

# Mapping from spectra table adduct strings to mass correction (in Da)
# These are the adducts defined in dataset_config.json -> adducts -> from_spectra_table
# Computed using monoisotopic masses from config
SPECTRA_ADDUCT_MASS_CORRECTION = {
    '[M+H]+':           PROTON_MASS,                           # +H
    '[M-H]-':          -PROTON_MASS,                           # -H
    '[M+Na]+':          22.98976928,                           # +Na
    '[M+K]+':           38.96370668,                           # +K
    '[M+NH4]+':         14.003074 + 4 * PROTON_MASS,           # +N + 4H
    '[M+Cl]-':          34.96885268,                           # +Cl
    '[M+HCOOH-H]-':     PROTON_MASS + 12.0 + 2 * 15.99491462,  # +H + C + 2O
    '[M+CH3COOH-H]-':   2 * 12.0 + 3 * PROTON_MASS + 2 * 15.99491462,  # +2C + 3H + 2O
    '[M]+':            -ELECTRON_MASS,                         # -e (radical cation)
    # [M-C3H6+H]+ = M loses C3H6 (propylene), gains H+
    # C3H6 mass = 3*12.0 + 6*PROTON_MASS
    '[M-C3H6+H]+':     PROTON_MASS - 3 * 12.0 - 6 * PROTON_MASS,
}


# Formula composition delta for spectra table adduct strings.
# Values represent atoms added to the neutral molecule M to form the ion.
# Negative values mean atoms removed (e.g. deprotonation).
SPECTRA_ADDUCT_FORMULA_DELTA = {
    '[M+H]+':           {'H': 1},
    '[M-H]-':           {'H': -1},
    '[M+Na]+':          {'Na': 1},
    '[M+K]+':           {'K': 1},
    '[M+NH4]+':         {'N': 1, 'H': 4},
    '[M+Cl]-':          {'Cl': 1},
    '[M+HCOOH-H]-':     {'C': 1, 'H': 1, 'O': 2},  # net: +HCOO (formate)
    '[M+CH3COOH-H]-':   {'C': 2, 'H': 3, 'O': 2},  # net: +CH3COO
    '[M]+':             {},
    '[M-C3H6+H]+':      {'C': -3, 'H': -5},  # lose C3H6, gain H+ → net: -C3H5
}


def spectra_adduct_formula_delta(adduct: str, element_names: List[str]) -> np.ndarray:
    """
    Get the atom-count delta for a spectra table adduct string.

    Args:
        adduct: Adduct string from spectra table (e.g. '[M+H]+').
        element_names: Ordered list of element symbols.

    Returns:
        Integer array of shape (len(element_names),) representing atoms
        added to (or removed from) the neutral molecule to form the ion.
        Unknown adducts return an all-zero array.
    """
    delta = np.zeros(len(element_names), dtype=np.int64)
    if not adduct:
        return delta
    mapping = SPECTRA_ADDUCT_FORMULA_DELTA.get(adduct.strip(), {})
    element_to_index = {name: i for i, name in enumerate(element_names)}
    for element, count in mapping.items():
        if element in element_to_index:
            delta[element_to_index[element]] = count
    return delta

ADDUCT_SYNONYMS = {
    '[M+FA-H]-': '[M+HCOOH-H]-'
}


def spectra_adduct_mass_correction(adduct: str) -> float:
    """Get mass correction (in Da) for a spectra table adduct string.

    Args:
        adduct: Adduct string from spectra table (e.g. '[M+H]+', '[M+Na]+')

    Returns:
        Mass correction in Daltons. Returns 0.0 for unknown adducts.
    """
    if not adduct:
        return 0.0
    return SPECTRA_ADDUCT_MASS_CORRECTION.get(adduct.strip(), 0.0)


def is_spectra_adduct_known(adduct: str) -> bool:
    """Check if a spectra table adduct is in the known correction mapping."""
    if not adduct:
        return False
    return adduct.strip() in SPECTRA_ADDUCT_MASS_CORRECTION


def ion_mass_correction(ion: str) -> float:
    """Get mass correction (in Da) for a normalized ion string.

    Args:
        ion: Normalized ion string (e.g., '+H', '-H', '2H', '0')

    Returns:
        Mass correction in Daltons. Positive = protonated, Negative = deprotonated.
    """
    if not ion or not ion.strip():
        return 0.0
    return ION_MASS_CORRECTION.get(ion.strip(), 0.0)


def normalize_adduct_ion_set(ions: set) -> set:
    """
    Normalize a set of ion strings.

    Args:
        ions: Set of raw ion strings

    Returns:
        Set of normalized ion strings
    """
    return {normalize_adduct_ion(ion) for ion in ions}
