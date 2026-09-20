"""
Config Generator for Dataset
============================

Scans the database AND fragment tree cache to collect statistics and configuration.

Usage:
    python scripts/preprocess/generate_dataset_config.py \
        --db data/database/spectraverse-with-anchor.db \
        --output data/configs/dataset_config.json \
        --fragment-cache data/processed/fragment-tree-cache
"""

import argparse
import json
import math
import re
import sqlite3
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Set
import datetime

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.data.adduct_normalizer import normalize_adduct_ion, ADDUCT_SYNONYMS


from rdkit.Chem import GetPeriodicTable


def get_element_monoisotopic_mass(element_symbol: str) -> float:
    """Get monoisotopic mass from RDKit (most abundant isotope).

    Args:
        element_symbol: Element symbol (e.g., 'C', 'Cl', 'Br')

    Returns:
        Monoisotopic mass in Da. Returns 0.0 if element not found.
    """
    pt = GetPeriodicTable()
    try:
        atomic_num = pt.GetAtomicNumber(element_symbol)
        return pt.GetMostCommonIsotopeMass(atomic_num)
    except Exception:
        return 0.0


def collect_adducts_from_spectra(con: sqlite3.Connection) -> List[str]:
    """Collect unique adduct strings from spectra table."""
    cur = con.cursor()
    cur.execute("SELECT DISTINCT adduct FROM spectra WHERE adduct IS NOT NULL AND adduct != ''")
    return sorted([row[0] for row in cur.fetchall() if row[0]])


def collect_adducts_from_fragment_tree_cache(cache_dir: Path, sample_limit: int = 10000) -> Set[str]:
    """Collect unique adduct ions from fragment tree JSON files in cache.

    Ion strings are normalized to handle annotation artifacts (small decimals).
    """
    adduct_ions = set()

    if not cache_dir or not cache_dir.exists():
        return adduct_ions

    files = sorted(cache_dir.glob("*.json"))[:sample_limit]

    for json_path in files:
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            tree = data.get("tree", {})
            for fragment in tree.get("fragments", []):
                ion = fragment.get("ion", "")
                if ion and ion.strip():
                    # Normalize to handle annotation artifacts (small decimals)
                    normalized = normalize_adduct_ion(ion)
                    if normalized:
                        adduct_ions.add(normalized)

            # Also check nested children
            for fragment in tree.get("fragments", []):
                for child in fragment.get("children", []):
                    ion = child.get("ion", "")
                    if ion and ion.strip():
                        normalized = normalize_adduct_ion(ion)
                        if normalized:
                            adduct_ions.add(normalized)
        except Exception:
            continue

    return adduct_ions


def collect_atom_types_from_database(con: sqlite3.Connection, min_fraction: float = 0.001) -> List[str]:
    """Collect atom types from molecular formulas in the database.

    Parses all formulas to find unique elements. Returns elements sorted
    by frequency (descending), including all elements that appear in at
    least `min_fraction` of molecules with formulas.

    Args:
        con: SQLite connection
        min_fraction: Minimum fraction of molecules an element must appear in
            to be included. Default 0.001 = 0.1%

    Returns:
        List of element symbols sorted by frequency descending.
    """
    cur = con.cursor()
    cur.execute("SELECT formula FROM molecules WHERE formula IS NOT NULL AND formula != ''")

    element_mol_count = {}
    total_molecules = 0

    for row in cur.fetchall():
        formula = row[0]
        if not formula:
            continue
        total_molecules += 1

        # Find all unique elements in this formula
        elements_in_formula = set(re.findall(r'[A-Z][a-z]*', formula))
        for element in elements_in_formula:
            element_mol_count[element] = element_mol_count.get(element, 0) + 1

    if not element_mol_count:
        # Fallback to default if no formulas
        return ["C", "H", "O", "N", "S", "P"]

    # Sort by frequency descending
    sorted_elements = sorted(element_mol_count.items(), key=lambda x: x[1], reverse=True)

    # Keep elements above threshold
    selected = [element for element, count in sorted_elements
                if count / total_molecules >= min_fraction]

    # Always ensure at least C, H, O are included (should already be there)
    if not selected:
        selected = ["C", "H", "O", "N", "S", "P"]

    return selected


def collect_element_statistics(con: sqlite3.Connection, atom_types: List[str], max_weight: float = 20.0) -> Dict:
    """Collect per-element statistics from molecular formulas and compute loss weights.

    Statistics computed for each element:
      - nonzero_fraction: fraction of molecules containing this element
      - mean_when_nonzero: mean count among molecules where element > 0
      - median_when_nonzero: median count among molecules where element > 0
      - std_when_nonzero: standard deviation among molecules where element > 0
      - max_count: maximum count observed

    Loss weight formula (addresses both class imbalance and value-range mismatch):
        raw_weight = 1.0 / (nonzero_fraction * median_when_nonzero)
        weight = clip(raw_weight, min=1.0, max=max_weight)

    Rationale:
      - nonzero_fraction handles class imbalance (rare elements get higher weight).
      - median_when_nonzero normalizes gradient magnitude: predicting C off by 1
        is ~5% error, but predicting Cl off by 1 is 100% error. Without this,
        SmoothL1Loss treats both as equal absolute error.
      - clip lower bound to 1.0 so common elements (CHON) are not down-weighted.
      - clip upper bound to max_weight to prevent gradient explosion from
        extremely rare elements (e.g. Br, I).

    Args:
        con: SQLite connection
        atom_types: Ordered list of element symbols to collect stats for
        max_weight: Upper cap for element loss weights

    Returns:
        Dict with keys:
          - 'element_stats': {element_symbol: {stat_name: value, ...}, ...}
          - 'element_loss_weights_zero': [weight_for target==0, ...]
          - 'element_loss_weights_nonzero': [weight_for target>0, ...]
            (lists aligned with atom_types input order)
    """
    assert atom_types, "atom_types must not be empty"
    cur = con.cursor()
    cur.execute("SELECT formula FROM molecules WHERE formula IS NOT NULL AND formula != ''")

    # Accumulate counts per element
    element_counts = {e: [] for e in atom_types}
    total_molecules = 0

    for row in cur.fetchall():
        formula = row[0]
        if not formula:
            continue
        total_molecules += 1

        # Parse counts for this formula
        counts_in_formula = {}
        for element, count_str in re.findall(r'([A-Z][a-z]*)(\d*)', formula):
            count = int(count_str) if count_str else 1
            counts_in_formula[element] = count

        for e in atom_types:
            element_counts[e].append(counts_in_formula.get(e, 0))

    element_stats = {}
    element_loss_weights_zero = []
    element_loss_weights_nonzero = []

    for e in atom_types:
        counts = element_counts[e]
        nonzero_counts = [c for c in counts if c > 0]
        nonzero_fraction = len(nonzero_counts) / max(total_molecules, 1)

        if nonzero_counts:
            mean_nz = statistics.mean(nonzero_counts)
            median_nz = statistics.median(nonzero_counts)
            std_nz = statistics.stdev(nonzero_counts) if len(nonzero_counts) > 1 else 0.0
            max_c = max(nonzero_counts)
        else:
            mean_nz = 0.0
            median_nz = 0.0
            std_nz = 0.0
            max_c = 0

        zero_fraction = 1.0 - nonzero_fraction

        element_stats[e] = {
            'nonzero_fraction': nonzero_fraction,
            'zero_fraction': zero_fraction,
            'mean_when_nonzero': mean_nz,
            'median_when_nonzero': median_nz,
            'std_when_nonzero': std_nz,
            'max_count': max_c,
        }

        # Compute zero-position weight (weight for target == 0)
        # Rationale: rare elements have high zero_fraction, so predicting 0 is
        # the "default" and should not be over-penalized. Conversely, when an
        # element never appears as 0 (zero_fraction == 0), the few exceptions
        # are highly informative and deserve high weight.
        if zero_fraction > 0:
            raw_w0 = 1.0 / zero_fraction
        else:
            # zero_fraction == 0: element present in 100% of formulas.
            # Assign max_weight to the (nonexistent or extremely rare) zero cases.
            raw_w0 = max_weight
        w0 = max(1.0, min(raw_w0, max_weight))
        element_loss_weights_zero.append(float(w0))

        # Compute nonzero-position weight (weight for target > 0)
        # Rationale: upweight rare elements and normalize by typical count magnitude.
        if nonzero_fraction > 0 and median_nz > 0:
            raw_w1 = 1.0 / (nonzero_fraction * median_nz)
        else:
            # Element never appears or has zero median (shouldn't happen with valid data)
            raw_w1 = 1.0
        w1 = max(1.0, min(raw_w1, max_weight))
        element_loss_weights_nonzero.append(float(w1))

    return {
        'element_stats': element_stats,
        'element_loss_weights_zero': element_loss_weights_zero,
        'element_loss_weights_nonzero': element_loss_weights_nonzero,
    }


def _count_to_class(count: int, bins: List[int]) -> int:
    """Map an integer count to a class index using ordered bin edges."""
    cls = 0
    for threshold in bins:
        if count >= threshold:
            cls += 1
        else:
            break
    return cls


def compute_rare_element_statistics(
    con: sqlite3.Connection,
    atom_types: List[str],
    rare_elements: List[str],
    rare_element_bins: Dict[str, List[int]],
    max_class_weight: float = 100.0,
) -> Dict:
    """Compute per-class counts and CrossEntropy weights for rare elements.

    Statistics are computed on the training split (``is_test = 0``) because
    that is the distribution the classifier will be trained on.

    Args:
        con: SQLite connection
        atom_types: Ordered list of all element symbols
        rare_elements: List of rare element symbols to model as classification
        rare_element_bins: Dict mapping each rare element to bin edges
        max_class_weight: Upper cap for any class weight to avoid exploding
            gradients from tiny classes (e.g. Br/I).

    Returns:
        Dict with keys:
          - 'rare_element_class_counts': {element: [c0, c1, ..., cK]}
          - 'rare_element_class_weights': {element: [w0, w1, ..., wK]}
          - 'rare_element_class_to_count': {element: [rep0, rep1, ..., repK]}
            where rep_k is the representative integer count for class k.
    """
    assert rare_elements, "rare_elements must not be empty"
    cur = con.cursor()
    cur.execute("""
        SELECT m.formula
        FROM spectra s
        JOIN molecules m ON s.molecule_id = m.id
        WHERE s.is_test = 0
          AND s.ms_level = 2
          AND m.formula IS NOT NULL
          AND m.formula != ''
    """)

    counts_per_element: Dict[str, List[int]] = {e: [] for e in rare_elements}
    total_samples = 0

    for (formula,) in cur.fetchall():
        total_samples += 1
        formula_counts = {}
        for elem, count_str in re.findall(r'([A-Z][a-z]*)(\d*)', formula):
            formula_counts[elem] = int(count_str) if count_str else 1
        for e in rare_elements:
            counts_per_element[e].append(formula_counts.get(e, 0))

    class_counts = {}
    class_weights = {}
    class_to_count = {}

    for e in rare_elements:
        bins = rare_element_bins[e]
        num_classes = len(bins) + 1
        counts = [0] * num_classes
        for c in counts_per_element[e]:
            cls = _count_to_class(c, bins)
            cls = min(cls, num_classes - 1)
            counts[cls] += 1

        # Inverse-frequency weighting relative to the majority class (count=0).
        # This keeps the majority class weight at 1.0 and up-weights rare classes
        # proportionally to how much rarer they are, with an upper cap to avoid
        # gradient explosion for tiny classes (e.g. Br/I).
        weights = [1.0]
        majority_count = counts[0]
        for c in counts[1:]:
            if c > 0:
                w = majority_count / c
            else:
                w = max_class_weight
            weights.append(min(w, max_class_weight))

        # Representative counts: lower bound of each bin
        representatives = [0] + list(bins)

        class_counts[e] = counts
        class_weights[e] = weights
        class_to_count[e] = representatives

    return {
        'rare_element_class_counts': class_counts,
        'rare_element_class_weights': class_weights,
        'rare_element_class_to_count': class_to_count,
    }


def _extract_formulas_from_fragment_tree(node: dict) -> list:
    """Recursively extract all fragment formulas from a fragment tree node.

    Args:
        node: A fragment node dict with keys 'formula', 'children', etc.

    Returns:
        List of formula strings for this node and all descendants.
    """
    formulas = []
    formula = node.get('formula', '')
    if formula:
        formulas.append(formula)
    for child in node.get('children', []):
        formulas.extend(_extract_formulas_from_fragment_tree(child))
    return formulas


def collect_element_statistics_from_fragments(
    cache_dir: Path,
    atom_types: List[str],
    max_weight: float = 20.0,
    sample_limit: int = None,
) -> Dict:
    """Collect per-element statistics from fragment tree cache.

    This traverses all fragment tree JSON files in the cache directory,
    recursively extracting formulas from every fragment node (including
    the root/precursor). The resulting statistics reflect the actual
    distribution of elements at the *fragment* level, which is what the
    atom count loss operates on during training.

    Args:
        cache_dir: Path to fragment-tree-cache directory
        atom_types: Ordered list of element symbols
        max_weight: Upper cap for element loss weights
        sample_limit: If set, only process this many files (for testing)

    Returns:
        Dict with keys:
          - 'fragment_element_stats': {element: {stats}, ...}
          - 'fragment_element_loss_weights_zero': [w0 for atom_types[0], ...]
          - 'fragment_element_loss_weights_nonzero': [w1 for atom_types[0], ...]
    """
    assert atom_types, "atom_types must not be empty"

    # Accumulate counts per element across all fragments
    element_counts = {e: [] for e in atom_types}
    total_fragments = 0
    files_processed = 0
    files_skipped = 0

    json_files = sorted(cache_dir.glob("*.json"))
    if sample_limit is not None:
        json_files = json_files[:sample_limit]

    for json_path in json_files:
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception:
            files_skipped += 1
            continue

        tree = data.get("tree") or {}
        root_fragments = tree.get("fragments", [])
        if not root_fragments:
            continue

        # Recursively extract all fragment formulas from the tree
        formulas = _extract_formulas_from_fragment_tree(root_fragments[0])

        for formula in formulas:
            if not formula:
                continue
            total_fragments += 1

            # Parse counts for this fragment formula
            counts_in_formula = {}
            for element, count_str in re.findall(r'([A-Z][a-z]*)(\d*)', formula):
                count = int(count_str) if count_str else 1
                counts_in_formula[element] = count

            for e in atom_types:
                element_counts[e].append(counts_in_formula.get(e, 0))

        files_processed += 1
        if files_processed % 10000 == 0:
            print(f"  Processed {files_processed}/{len(json_files)} fragment tree files...")

    if files_skipped > 0:
        print(f"  [WARN] Skipped {files_skipped} unreadable JSON files")

    print(f"  Total fragments collected: {total_fragments:,}")

    # Compute statistics and weights
    element_stats = {}
    fragment_loss_weights_zero = []
    fragment_loss_weights_nonzero = []

    for e in atom_types:
        counts = element_counts[e]
        if not counts:
            # No fragments seen for this element (shouldn't happen with valid data)
            nonzero_fraction = 0.0
            median_nz = 0.0
        else:
            nonzero_counts = [c for c in counts if c > 0]
            nonzero_fraction = len(nonzero_counts) / len(counts)
            median_nz = statistics.median(nonzero_counts) if nonzero_counts else 0.0

        zero_fraction = 1.0 - nonzero_fraction

        element_stats[e] = {
            'nonzero_fraction': nonzero_fraction,
            'zero_fraction': zero_fraction,
            'median_when_nonzero': median_nz,
        }

        # w0: weight for target == 0
        if zero_fraction > 0:
            raw_w0 = 1.0 / zero_fraction
        else:
            raw_w0 = max_weight
        w0 = max(1.0, min(raw_w0, max_weight))
        fragment_loss_weights_zero.append(float(w0))

        # w1: weight for target > 0
        if nonzero_fraction > 0 and median_nz > 0:
            raw_w1 = 1.0 / (nonzero_fraction * median_nz)
        else:
            raw_w1 = 1.0
        w1 = max(1.0, min(raw_w1, max_weight))
        fragment_loss_weights_nonzero.append(float(w1))

    return {
        'fragment_element_stats': element_stats,
        'fragment_element_loss_weights_zero': fragment_loss_weights_zero,
        'fragment_element_loss_weights_nonzero': fragment_loss_weights_nonzero,
    }


def collect_adduct_train_counts(con: sqlite3.Connection) -> Dict[str, int]:
    """Collect per-adduct spectrum counts for the training split.

    Returns:
        Dict mapping adduct string to number of training spectra.
    """
    cur = con.cursor()
    cur.execute("""
        SELECT adduct, COUNT(*)
        FROM spectra
        WHERE is_test = 0
          AND ms_level = 2
          AND adduct IS NOT NULL
          AND adduct != ''
        GROUP BY adduct
    """)
    counts = {}
    for adduct, count in cur.fetchall():
        adduct = ADDUCT_SYNONYMS.get(adduct, adduct)
        counts[adduct] = counts.get(adduct, 0) + count
    return counts


def compute_adduct_oversample_factors(
    counts: Dict[str, int],
    strategy: str = 'sqrt',
    max_factor: float = 5.0,
    min_factor: float = 1.0,
    custom: Dict[str, float] = None,
) -> Dict[str, float]:
    """Compute per-adduct oversampling factors for the training set.

    The goal is to up-sample rare adduct forms so their gradients are not
    drowned out by common adducts (e.g. [M+H]+, [M-H]-).

    Args:
        counts: Mapping from adduct string to training spectrum count.
        strategy: 'none', 'sqrt', 'linear', or 'log'.
        max_factor: Upper cap on oversampling factor.
        min_factor: Lower floor (usually 1.0 = no change).
        custom: Optional mapping of adduct -> factor overrides.

    Returns:
        Mapping from adduct string to oversampling factor (>= min_factor).
    """
    if not counts:
        return {}
    if strategy == 'none':
        return {adduct: 1.0 for adduct in counts}

    max_count = max(counts.values()) if counts else 1
    factors = {}
    for adduct, count in counts.items():
        ratio = max_count / max(count, 1)
        if strategy == 'sqrt':
            raw = ratio ** 0.5
        elif strategy == 'linear':
            raw = ratio
        elif strategy == 'log':
            raw = math.log2(ratio) + 1.0
        else:
            raw = 1.0
        factors[adduct] = max(min_factor, min(raw, max_factor))

    if custom:
        for adduct, factor in custom.items():
            if adduct in factors:
                factors[adduct] = max(min_factor, min(factor, max_factor))

    return factors


def collect_composition_train_counts(con: sqlite3.Connection) -> Dict[str, int]:
    """Count element-set compositions in the training split.

    Groups samples by the set of elements present in their molecular formula
    (e.g. 'CHO', 'CHON', 'CHONCl').  This is used to compute per-composition
    oversampling factors for rare compositions.

    Returns:
        Dict mapping element-set string (sorted) to training spectrum count.
    """
    cur = con.cursor()
    cur.execute("""
        SELECT m.formula
        FROM spectra s
        JOIN molecules m ON s.molecule_id = m.id
        WHERE s.is_test = 0
          AND s.ms_level = 2
          AND m.formula IS NOT NULL
          AND m.formula != ''
    """)
    from collections import Counter
    counts = Counter()
    for (formula,) in cur.fetchall():
        elems = sorted(set(re.findall(r'[A-Z][a-z]*', formula)))
        counts[''.join(elems)] += 1
    return dict(counts)


def collect_statistics(con: sqlite3.Connection) -> Dict:
    """Collect dataset statistics."""
    cur = con.cursor()
    stats = {}

    # Total spectra
    cur.execute("SELECT COUNT(*) FROM spectra")
    stats['total_spectra'] = cur.fetchone()[0]

    # Train/test split
    cur.execute("SELECT COUNT(*) FROM spectra WHERE is_test = 0")
    stats['train_spectra'] = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM spectra WHERE is_test = 1")
    stats['test_spectra'] = cur.fetchone()[0]

    # MS level
    cur.execute("SELECT COUNT(*) FROM spectra WHERE ms_level = 2")
    stats['ms2_spectra'] = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM spectra WHERE ms_level = 1")
    stats['ms1_spectra'] = cur.fetchone()[0]

    # Anchor molecules
    cur.execute("SELECT COUNT(*) FROM molecules WHERE is_anchor = 1")
    stats['anchor_molecules'] = cur.fetchone()[0]

    # Check anchor_spectra table
    cur.execute("SELECT COUNT(*) FROM anchor_spectra")
    stats['anchor_spectra_in_table'] = cur.fetchone()[0]

    # With fragment tree
    cur.execute("SELECT COUNT(*) FROM spectra WHERE fragment_tree_json IS NOT NULL AND fragment_tree_json != ''")
    stats['with_fragment_tree_in_db'] = cur.fetchone()[0]

    # With peaks
    cur.execute("SELECT COUNT(*) FROM spectra WHERE peaks_json IS NOT NULL AND peaks_json != ''")
    stats['with_peaks'] = cur.fetchone()[0]

    return stats


def generate_config(
    db_path: str,
    output_path: str,
    fingerprint_cache_dir: str = "data/processed/fingerprints",
    fragment_cache_dir: str = "data/processed/fragment-tree-cache",
    encoding_config_path: str = None,
    adduct_oversample_strategy: str = 'sqrt',
    adduct_oversample_max: float = 5.0,
    adduct_oversample_min: float = 1.0,
    adduct_oversample_custom: str = None,
    rare_elements: List[str] = None,
    rare_element_threshold: float = 0.15,
    rare_element_bins: Dict[str, List[int]] = None,
    rare_element_max_class_weight: float = 100.0,
    element_weight_max: float = 20.0,
    composition_oversample_strategy: str = 'sqrt',
    composition_oversample_max: float = 5.0,
    composition_oversample_min: float = 1.0,
) -> Dict:
    """Generate dataset configuration."""

    db_path = Path(db_path)
    fragment_cache_dir = Path(fragment_cache_dir) if fragment_cache_dir else None

    con = sqlite3.connect(str(db_path))

    # Collect atom types from molecular formulas
    atom_types = collect_atom_types_from_database(con)
    atom_masses = [get_element_monoisotopic_mass(e) for e in atom_types]

    # Collect per-element statistics and derive loss weights (molecule-level)
    element_stats_result = collect_element_statistics(con, atom_types, max_weight=element_weight_max)

    # Determine rare elements for count classification (E21)
    if rare_elements is None:
        rare_elements = [
            e for e in atom_types
            if element_stats_result['element_stats'][e]['nonzero_fraction'] <= rare_element_threshold
        ]
    rare_elements = [e for e in rare_elements if e in atom_types]

    if rare_elements and rare_element_bins is None:
        # Default bins: {0,1,2,3+}. Fluorine often appears as CF3, so use finer bins.
        rare_element_bins = {e: [1, 2, 3] for e in rare_elements}
        if 'F' in rare_element_bins:
            rare_element_bins['F'] = [1, 2, 3, 4, 5, 6]

    # Collect per-adduct training counts and compute oversampling factors
    adduct_train_counts = collect_adduct_train_counts(con)
    custom_overrides = None
    if adduct_oversample_custom:
        try:
            custom_overrides = json.loads(adduct_oversample_custom)
        except json.JSONDecodeError as e:
            raise ValueError(f"--adduct-oversample-custom is not valid JSON: {e}")
    adduct_oversample_factors = compute_adduct_oversample_factors(
        adduct_train_counts,
        strategy=adduct_oversample_strategy,
        max_factor=adduct_oversample_max,
        min_factor=adduct_oversample_min,
        custom=custom_overrides,
    )

    # Collect fragment-level element statistics from cache (if available)
    fragment_stats_result = None
    if fragment_cache_dir and fragment_cache_dir.exists():
        print(f"Collecting fragment-level element statistics from {fragment_cache_dir}...")
        fragment_stats_result = collect_element_statistics_from_fragments(
            fragment_cache_dir, atom_types, max_weight=20.0
        )

    # Collect element-composition training counts (always, needed for edge split)
    composition_train_counts = collect_composition_train_counts(con)
    composition_oversample_factors = None
    if composition_oversample_strategy != 'none':
        composition_oversample_factors = compute_adduct_oversample_factors(
            composition_train_counts,
            strategy=composition_oversample_strategy,
            max_factor=composition_oversample_max,
            min_factor=composition_oversample_min,
        )
        print(f"  Composition oversampling ({composition_oversample_strategy}): "
              f"{len(composition_train_counts)} compositions")
        for comp, factor in sorted(composition_oversample_factors.items(),
                                   key=lambda x: x[1], reverse=True):
            count = composition_train_counts.get(comp, 0)
            print(f"      {comp}: count={count}, factor={factor:.2f}")

    config = {
        'version': 1,
        'database_path': str(db_path),
        'generated_at': None,
        'statistics': collect_statistics(con),
        'adducts': {
            # Reserve 'Unknown' at index 0 for adducts not in the known list
            # or for adduct masking during training
            'from_spectra_table': ['Unknown'] + sorted(collect_adducts_from_spectra(con)),
            'from_fragment_tree': [],  # Will be filled from cache
            'train_counts': adduct_train_counts,
            'oversample_factors': adduct_oversample_factors,
        },
        'formulas': {
            'atom_types': atom_types,
            'atom_masses': atom_masses,
            'element_stats': element_stats_result['element_stats'],
            'element_loss_weights_zero': element_stats_result['element_loss_weights_zero'],
            'element_loss_weights_nonzero': element_stats_result['element_loss_weights_nonzero'],
            'composition_counts': composition_train_counts,
            'composition_oversample_factors': composition_oversample_factors,
        },
        'fingerprints': {
            'dimension': 7075,
            'morgan_dim': 2048,
            'maccs_dim': 167,
            'kr_dim': 4860,
            'storage_format': 'pickle',
            'output_type': 'count',
            'encoder_type': 'triple_fingerprint',
        },
        'fragment_tree_cache': {
            'directory': str(fragment_cache_dir) if fragment_cache_dir else None,
        },
        'fingerprint_cache': {
            'directory': fingerprint_cache_dir,
            'file_pattern': '{molecule_id}.pkl'
        }
    }

    # Add rare element classification stats if requested (E21)
    if rare_elements and rare_element_bins:
        print(f"Computing rare-element classification stats for {rare_elements}...")
        rare_stats = compute_rare_element_statistics(
            con, atom_types, rare_elements, rare_element_bins,
            max_class_weight=rare_element_max_class_weight,
        )
        config['formulas']['rare_elements'] = rare_elements
        config['formulas']['rare_element_bins'] = rare_element_bins
        config['formulas']['rare_element_class_counts'] = rare_stats['rare_element_class_counts']
        config['formulas']['rare_element_class_weights'] = rare_stats['rare_element_class_weights']
        config['formulas']['rare_element_class_to_count'] = rare_stats['rare_element_class_to_count']

    # Add fragment-level statistics if available
    if fragment_stats_result is not None:
        config['formulas']['fragment_element_stats'] = fragment_stats_result['fragment_element_stats']
        config['formulas']['fragment_element_loss_weights_zero'] = fragment_stats_result['fragment_element_loss_weights_zero']
        config['formulas']['fragment_element_loss_weights_nonzero'] = fragment_stats_result['fragment_element_loss_weights_nonzero']

    # Collect fragment tree adduct ions from cache
    if fragment_cache_dir and fragment_cache_dir.exists():
        ft_adducts = collect_adducts_from_fragment_tree_cache(fragment_cache_dir)
        config['adducts']['from_fragment_tree'] = sorted(ft_adducts)

    # Update counts
    config['adducts']['num_adducts_from_spectra'] = len(config['adducts']['from_spectra_table'])
    config['adducts']['num_adducts_from_fragment_tree'] = len(config['adducts']['from_fragment_tree'])

    config['generated_at'] = datetime.datetime.now().isoformat()

    con.close()

    # Override fingerprint section if encoding config provided
    if encoding_config_path:
        encoding_config_path = Path(encoding_config_path)
        if encoding_config_path.exists():
            with open(encoding_config_path, 'r', encoding='utf-8') as f:
                enc_cfg = json.load(f)
            config['fingerprints'] = {
                'dimension': enc_cfg['dimension'],
                'storage_format': enc_cfg.get('storage_format', 'pickle'),
                'output_type': 'continuous',
                'encoder_type': enc_cfg['encoder_type'],
            }
            # Update cache directory to the directory containing the encoding config
            config['fingerprint_cache']['directory'] = str(encoding_config_path.parent)
            print(f"  [INFO] Overriding fingerprint config from {encoding_config_path}")
            print(f"         encoder_type={enc_cfg['encoder_type']}, dimension={enc_cfg['dimension']}")
        else:
            print(f"  [WARN] Encoding config not found: {encoding_config_path}")

    # Write output
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print(f"Configuration saved to {output_path}")
    print(f"  - Total spectra: {config['statistics']['total_spectra']}")
    print(f"  - Train spectra: {config['statistics']['train_spectra']}")
    print(f"  - Test spectra: {config['statistics']['test_spectra']}")
    print(f"  - Anchor molecules: {config['statistics']['anchor_molecules']}")
    print(f"  - Adducts from spectra: {config['adducts']['num_adducts_from_spectra']}")
    print(f"  - Adducts from fragment tree: {config['adducts']['num_adducts_from_fragment_tree']}")
    print(f"  - Adduct oversampling strategy: {adduct_oversample_strategy} "
          f"(max={adduct_oversample_max}, min={adduct_oversample_min})")
    for adduct, factor in sorted(config['adducts']['oversample_factors'].items(),
                                 key=lambda x: x[1], reverse=True):
        count = config['adducts']['train_counts'].get(adduct, 0)
        print(f"      {adduct}: count={count}, factor={factor:.2f}")
    if config['adducts']['from_fragment_tree']:
        print(f"  - Fragment tree adduct ions: {config['adducts']['from_fragment_tree']}")
    print(f"  - Atom types ({len(config['formulas']['atom_types'])}): {config['formulas']['atom_types']}")
    print(f"  - Atom masses: {config['formulas']['atom_masses']}")
    print(f"  - Molecular representation: {config['fingerprints']['encoder_type']} "
          f"(dim={config['fingerprints']['dimension']}, type={config['fingerprints']['output_type']})")
    print(f"  - Element loss weights (molecule-level, zero):     {config['formulas']['element_loss_weights_zero']}")
    print(f"  - Element loss weights (molecule-level, nonzero):  {config['formulas']['element_loss_weights_nonzero']}")
    for i, e in enumerate(config['formulas']['atom_types']):
        stats = config['formulas']['element_stats'][e]
        w0 = config['formulas']['element_loss_weights_zero'][i]
        w1 = config['formulas']['element_loss_weights_nonzero'][i]
        print(f"      {e}: mol_nz={stats['nonzero_fraction']:.4f}, "
              f"w0={w0:.2f}, w1={w1:.2f}")

    if 'rare_elements' in config['formulas']:
        print(f"  - Rare element count classification (E21):")
        for e in config['formulas']['rare_elements']:
            bins = config['formulas']['rare_element_bins'][e]
            counts = config['formulas']['rare_element_class_counts'][e]
            weights = config['formulas']['rare_element_class_weights'][e]
            reps = config['formulas']['rare_element_class_to_count'][e]
            print(f"      {e}: bins={bins}, classes={len(weights)}")
            for cls, (c, w, r) in enumerate(zip(counts, weights, reps)):
                print(f"        cls={cls} (count>={r}): n={c}, weight={w:.2f}")

    if 'fragment_element_loss_weights_zero' in config['formulas']:
        print(f"  - Element loss weights (fragment-level, zero):     {config['formulas']['fragment_element_loss_weights_zero']}")
        print(f"  - Element loss weights (fragment-level, nonzero):  {config['formulas']['fragment_element_loss_weights_nonzero']}")
        for i, e in enumerate(config['formulas']['atom_types']):
            frag_stats = config['formulas']['fragment_element_stats'][e]
            mol_stats = config['formulas']['element_stats'][e]
            fw0 = config['formulas']['fragment_element_loss_weights_zero'][i]
            fw1 = config['formulas']['fragment_element_loss_weights_nonzero'][i]
            mw0 = config['formulas']['element_loss_weights_zero'][i]
            mw1 = config['formulas']['element_loss_weights_nonzero'][i]
            print(f"      {e}: frag_nz={frag_stats['nonzero_fraction']:.4f}, "
                  f"fw0={fw0:.2f}, fw1={fw1:.2f}  "
                  f"|  mol_nz={mol_stats['nonzero_fraction']:.4f}, "
                  f"mw0={mw0:.2f}, mw1={mw1:.2f}")

    return config


def main():
    parser = argparse.ArgumentParser(description="Generate dataset configuration")
    parser.add_argument(
        '--db',
        type=str,
        default='data/database/spectraverse-with-anchor.db',
        help='Path to SQLite database'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='data/configs/dataset_config.json',
        help='Output path for config JSON'
    )
    parser.add_argument(
        '--fingerprint-cache',
        type=str,
        default='data/processed/fingerprints',
        help='Directory containing fingerprint pickle files'
    )
    parser.add_argument(
        '--fragment-cache',
        type=str,
        default='data/processed/fragment-tree-cache',
        help='Directory containing fragment tree JSON files'
    )
    parser.add_argument(
        '--encoding-config',
        type=str,
        default=None,
        help='Path to molecular_encoding_config.json (e.g. from generate_molecular_encodings.py). '
             'If provided, the fingerprints section will be updated to match the encoder.'
    )
    parser.add_argument(
        '--adduct-oversample-strategy',
        type=str,
        default='sqrt',
        choices=['none', 'sqrt', 'linear', 'log'],
        help='Strategy for computing per-adduct oversampling factors for the training set. '
             'none: all factors = 1.0; sqrt: sqrt(N_max/N_adduct); linear: N_max/N_adduct; '
             'log: log2(N_max/N_adduct) + 1.'
    )
    parser.add_argument(
        '--adduct-oversample-max',
        type=float,
        default=5.0,
        help='Maximum oversampling factor for any adduct.'
    )
    parser.add_argument(
        '--adduct-oversample-min',
        type=float,
        default=1.0,
        help='Minimum oversampling factor for any adduct.'
    )
    parser.add_argument(
        '--adduct-oversample-custom',
        type=str,
        default=None,
        help='Optional JSON dict of custom adduct -> factor overrides, e.g. '
             '\'{"[M+Cl]-": 8.0}\'. Applied after strategy-based factors.'
    )
    parser.add_argument(
        '--rare-elements',
        type=str,
        default='auto',
        help='Comma-separated list of element symbols to model with count classification '
             '(E21), or "auto" to select elements with nonzero_fraction <= --rare-element-threshold.'
    )
    parser.add_argument(
        '--rare-element-threshold',
        type=float,
        default=0.15,
        help='Nonzero fraction threshold for auto-selecting rare elements (E21).'
    )
    parser.add_argument(
        '--rare-element-bins',
        type=str,
        default=None,
        help='Optional JSON dict of element -> bin edges, e.g. '
             '\'{"S": [1,2,3], "F": [1,2,3,4,5,6]}\'.'
    )
    parser.add_argument(
        '--rare-element-max-class-weight',
        type=float,
        default=100.0,
        help='Maximum per-class CrossEntropy weight for rare element classification (E21).'
    )
    parser.add_argument(
        '--element-weight-max',
        type=float,
        default=20.0,
        help='Maximum per-element regression loss weight '
             '(zero/nonzero). Set to 1.0 to disable element-specific weighting.'
    )
    parser.add_argument(
        '--composition-oversample-strategy',
        type=str,
        default='sqrt',
        choices=['none', 'sqrt', 'linear', 'log'],
        help='Strategy for element-composition oversampling. '
             '"none" disables it.'
    )
    parser.add_argument(
        '--composition-oversample-max',
        type=float,
        default=5.0,
        help='Maximum oversample factor per composition.'
    )
    parser.add_argument(
        '--composition-oversample-min',
        type=float,
        default=1.0,
        help='Minimum oversample factor per composition.'
    )
    args = parser.parse_args()

    if args.rare_elements.lower() == 'auto':
        rare_elements_arg = None
    else:
        rare_elements_arg = [e.strip() for e in args.rare_elements.split(',') if e.strip()]

    rare_element_bins_arg = None
    if args.rare_element_bins:
        rare_element_bins_arg = json.loads(args.rare_element_bins)

    generate_config(
        db_path=args.db,
        output_path=args.output,
        fingerprint_cache_dir=args.fingerprint_cache,
        fragment_cache_dir=args.fragment_cache,
        encoding_config_path=args.encoding_config,
        adduct_oversample_strategy=args.adduct_oversample_strategy,
        adduct_oversample_max=args.adduct_oversample_max,
        adduct_oversample_min=args.adduct_oversample_min,
        adduct_oversample_custom=args.adduct_oversample_custom,
        rare_elements=rare_elements_arg,
        rare_element_threshold=args.rare_element_threshold,
        rare_element_bins=rare_element_bins_arg,
        rare_element_max_class_weight=args.rare_element_max_class_weight,
        element_weight_max=args.element_weight_max,
        composition_oversample_strategy=args.composition_oversample_strategy,
        composition_oversample_max=args.composition_oversample_max,
        composition_oversample_min=args.composition_oversample_min,
    )


if __name__ == '__main__':
    main()