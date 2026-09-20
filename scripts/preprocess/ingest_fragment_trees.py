"""
Ingest pre-built MAGMa fragmentation tree JSON files into a SQLite database.

Reads the fragment_trees directory produced by build_fragment_trees.py,
matches each file to its spectrum in the database by (source, original_id),
and writes an ULTRA-COMPACT representation into the fragment_tree_json column.

The ultra-compact format uses integer peak indices instead of m/z or intensity
values -- the actual mass/intensity data is already stored in spectra.peaks_json.
Parent-child relationships are stored via integer array indices (parent_idx).

Full JSON files remain on disk as the source of truth; the DB column holds only
the structural information needed for training (formula, bond_breaks, ion, etc.).

Usage:
    python ingest_fragment_trees.py \
        --trees-dir data/fragment_trees \
        --db data/database/casmi-2022.db

    # Overwrite existing entries:
    python ingest_fragment_trees.py \
        --trees-dir data/fragment_trees \
        --db data/database/casmi-2022.db --overwrite
"""

import argparse
import json
import re
import sqlite3
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


# --------------------------------------------------------------------------- #
# JSON -> Ultra-compact converter
# --------------------------------------------------------------------------- #

def _build_peak_lookup(peaks_json: str):
    """Build lookup tables for matching fragment mz/intensity to peak indices.

    Returns (idx_by_key, precursors_candidates) where:
    - idx_by_key: {(round(mz,4), intensity)} -> list of peak indices
      (multiple indices possible when peaks share the same rounded mz)
    - precursor_candidates: list of peak indices where intensity == 0
      (likely the precursor ion peak, since MAGMa sets its intensity to 0)
    """
    peaks = json.loads(peaks_json)
    idx_by_key = {}
    precursor_candidates = []
    for idx, (mz, intensity) in enumerate(peaks):
        key = (round(mz, 4), round(intensity, 6))
        idx_by_key.setdefault(key, []).append(idx)
        # Precursor ion peaks typically have 0 intensity in MAGMa
        if intensity == 0:
            precursor_candidates.append(idx)
    return idx_by_key, precursor_candidates


def _find_peak_index(idx_by_key, mz, intensity):
    """Find peak index for a given mz/intensity pair.

    Strategy:
    1. Exact key match (rounded mz + rounded intensity)
    2. Fallback: match by mz only if multiple peaks share same mz
    3. Fallback: match by mz only, return first match

    Returns None if no match found.
    """
    key = (round(mz, 4), round(intensity, 6))
    candidates = idx_by_key.get(key, [])

    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        # Multiple peaks with same mz+intensity (unlikely but possible)
        return candidates[0]

    # Fallback: match by mz only
    mz_key = round(mz, 4)
    mz_only = [idx for (k_mz, _), idxs in idx_by_key.items() if k_mz == mz_key for idx in idxs]
    if mz_only:
        return mz_only[0]
    return None


def _parse_loss(loss_str: str):
    """Parse loss string like '-663.1925' -> float or None."""
    if not loss_str:
        return None
    try:
        return float(loss_str)
    except ValueError:
        return None


def _node_to_compact_idx(node: dict) -> dict | None:
    """Convert a fragment node from full format to compact format with peak indices.

    Drops: smiles, atoms, ion_delta, score, delta_h, id, children, mz, intensity.
    Keeps: formula, mass, ion, bond_breaks, loss.
    Adds: peak_idx, parent_idx (filled later by full_to_compact_with_peaks).
    """
    return {
        "formula": node.get("formula"),
        "mass": node.get("mass"),
        "ion": node.get("ion", ""),
        "bond_breaks": node.get("bond_breaks", 0),
        "loss": node.get("loss", ""),
        "peak_idx": None,   # filled after peak matching
        "parent_idx": None,  # filled after all nodes are indexed
    }


def full_to_compact(full: dict, peaks_json: str) -> dict:
    """Convert full JSON (from build_fragment_trees.py) to ultra-compact DB format.

    The ultra-compact format:
    - Replaces mz/intensity with integer peak_idx referencing spectra.peaks_json
    - Replaces parent_mass with integer parent_idx referencing fragments array
    - Drops all fields already in spectra/molecules tables

    Args:
        full: full JSON dict from build_fragment_trees.py
        peaks_json: the spectra.peaks_json string for this spectrum
    """
    tree = full.get("tree") or {}

    # Build peak lookup from the actual peaks_json
    idx_by_key, precursor_candidates = _build_peak_lookup(peaks_json)

    def collect_with_mz(nodes: list, out_list: list):
        for n in nodes:
            compact = _node_to_compact_idx(n)
            if compact:
                compact["_mz"] = n.get("mz")
                compact["_intensity"] = n.get("intensity", 0)
                out_list.append(compact)
            collect_with_mz(n.get("children", []), out_list)

    flat = []
    collect_with_mz(tree.get("fragments", []), flat)

    # Match each fragment to a peak index
    for f in flat:
        f["peak_idx"] = _find_peak_index(idx_by_key, f["_mz"], f["_intensity"])
        del f["_mz"]
        del f["_intensity"]

    # Build mass -> list of fragment indices lookup for parent resolution
    mass_to_idx: dict = {}
    for i, f in enumerate(flat):
        if f["mass"] is not None:
            m = round(f["mass"], 4)
            mass_to_idx.setdefault(m, []).append(i)

    # Resolve parent_idx via loss field
    for f in flat:
        loss_val = _parse_loss(f.get("loss", ""))
        if loss_val is not None and f.get("mass") is not None:
            parent_mass = round(f["mass"] + abs(loss_val), 4)
            candidates = mass_to_idx.get(parent_mass, [])
            if len(candidates) == 1:
                f["parent_idx"] = candidates[0]
            elif len(candidates) > 1:
                ion = f.get("ion", "")
                for idx in candidates:
                    cf = flat[idx]
                    if ion and cf.get("ion") == ion:
                        f["parent_idx"] = idx
                        break
                    elif not ion and not cf.get("ion"):
                        f["parent_idx"] = idx
                        break
                if f["parent_idx"] is None:
                    f["parent_idx"] = candidates[0]

    # Handle unexplained peaks: convert to integer index list
    unexplained_indices = []
    for p in tree.get("unexplained_peaks", []):
        idx = _find_peak_index(idx_by_key, p["mz"], p.get("intensity", 0))
        if idx is not None:
            unexplained_indices.append(idx)

    # Precursor index: first fragment with bond_breaks == 0
    precursor_idx = -1
    for i, f in enumerate(flat):
        if f["bond_breaks"] == 0:
            precursor_idx = i
            break

    # Build final fragments list (without temporary fields)
    final_fragments = [
        {
            "peak_idx": f["peak_idx"],
            "formula": f["formula"],
            "mass": f["mass"],
            "ion": f["ion"],
            "bond_breaks": f["bond_breaks"],
            "loss": f["loss"],
            "parent_idx": f["parent_idx"],
        }
        for f in flat
    ]

    return {
        "version": 1,
        "precursor_idx": precursor_idx,
        "fragments": final_fragments,
        "unexplained": unexplained_indices,
    }


# --------------------------------------------------------------------------- #
# Ingest logic
# --------------------------------------------------------------------------- #

def _load_json(path: str):
    """Load a single JSON file. Returns (path, data) or (path, None) on error."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return path, data
    except Exception:
        return path, None


def sanitize_id(original_id: str) -> str:
    """Must match the sanitization used in build_fragment_trees.py."""
    return re.sub(r"[^A-Za-z0-9\-.]", "_", str(original_id))


def build_spectrum_index(con: sqlite3.Connection):
    """Return dict (source, original_id) -> (spectrum_id, peaks_json) from the DB."""
    cur = con.cursor()
    cur.execute("SELECT id, source, original_id, peaks_json FROM spectra")
    return {(row[1], row[2]): (row[0], row[3]) for row in cur.fetchall()}


def ingest_for_db(
    db_path: Path, trees_dir: Path, overwrite: bool, workers: int, batch_size: int
):
    """Ingest fragment trees for a single database file."""
    print(f"\n[DB] {db_path}")

    con = sqlite3.connect(str(db_path))

    # Build lookup: (source, original_id) -> (spectrum_id, peaks_json)
    print("  Building spectrum index...", end=" ", flush=True)
    index = build_spectrum_index(con)
    print(f"{len(index)} spectra")

    # Collect JSON files
    all_json = list(trees_dir.glob("*.json"))
    print(f"  JSON files in trees-dir: {len(all_json)}")

    # Match files to spectra by source
    matched = []
    for jpath in all_json:
        stem = jpath.stem
        if "__" not in stem:
            continue
        source, _safe_id = stem.split("__", 1)
        if not any(k[0] == source for k in index):
            continue
        matched.append(jpath)

    print(f"  Candidate files (matching source): {len(matched)}")
    if not matched:
        con.close()
        return

    # Load JSON files in parallel
    print("  Loading JSON files...", end=" ", flush=True)
    loaded = {}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futs = {executor.submit(_load_json, str(p)): p for p in matched}
        for fut in as_completed(futs):
            path_str, data = fut.result()
            if data is not None:
                loaded[path_str] = data
    print(f"loaded {len(loaded)}, parse errors: {len(matched) - len(loaded)}")

    # Determine which spectra already have trees
    cur = con.cursor()
    if not overwrite:
        cur.execute(
            "SELECT id FROM spectra WHERE fragment_tree_json IS NOT NULL AND fragment_tree_json != ''"
        )
        already_done = {row[0] for row in cur.fetchall()}
    else:
        already_done = set()

    updates = []  # (fragment_tree_json, spectrum_id)
    not_found = 0
    skipped = 0
    error_count = 0
    unmatched_peaks = 0  # fragments that couldn't be mapped to peak indices

    for path_str, data in loaded.items():
        src = data.get("source")
        orig_id = data.get("original_id")
        status = data.get("status")

        if status == "error":
            error_count += 1
            continue

        key = (src, orig_id)
        if key not in index:
            not_found += 1
            continue

        spectrum_id, peaks_json = index[key]
        if spectrum_id in already_done:
            skipped += 1
            continue

        try:
            compact = full_to_compact(data, peaks_json)
        except Exception:
            error_count += 1
            continue

        # Count peak index coverage
        none_peaks = sum(1 for f in compact["fragments"] if f["peak_idx"] is None)
        unmatched_peaks += none_peaks

        updates.append((json.dumps(compact, ensure_ascii=False), spectrum_id))

    print(
        f"  To update: {len(updates)}, skipped: {skipped}, "
        f"not found: {not_found}, errors: {error_count}, "
        f"fragments without peak match: {unmatched_peaks}"
    )

    if not updates:
        con.close()
        return

    # Write in batches
    t0 = time.time()
    written = 0
    for i in range(0, len(updates), batch_size):
        batch = updates[i : i + batch_size]
        con.executemany(
            "UPDATE spectra SET fragment_tree_json = ? WHERE id = ?", batch
        )
        con.commit()
        written += len(batch)
        print(f"  Written {written}/{len(updates)}...", end="\r")

    print(f"\n  Done -- {written} rows updated in {time.time()-t0:.1f}s")
    con.close()


def find_db_files(db_arg: str):
    p = Path(db_arg)
    if p.is_file():
        return [p]
    if p.is_dir():
        files = sorted(p.glob("*.db"))
        if not files:
            sys.exit(f"No .db files found in directory: {p}")
        return files
    sys.exit(f"Path does not exist: {p}")


def main():
    parser = argparse.ArgumentParser(
        description="Ingest MAGMa fragment tree JSON files into a SQLite database"
    )
    parser.add_argument(
        "--trees-dir", required=True, help="Directory containing tree JSON files"
    )
    parser.add_argument(
        "--db", required=True, help="SQLite .db file or directory of .db files"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing fragment_tree_json entries (default: skip)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Workers for parallel JSON loading (default: 4)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=500, help="DB write batch size (default: 500)"
    )
    args = parser.parse_args()

    trees_dir = Path(args.trees_dir)
    if not trees_dir.is_dir():
        sys.exit(f"trees-dir does not exist: {trees_dir}")

    db_files = find_db_files(args.db)

    print(f"MAGMa Fragment Tree Ingestor (ultra-compact)")
    print(f"  Trees dir : {trees_dir}")
    print(f"  DB(s)     : {[str(f) for f in db_files]}")
    print(f"  Overwrite : {args.overwrite}")
    print(f"  Workers   : {args.workers}")

    for db_path in db_files:
        ingest_for_db(db_path, trees_dir, args.overwrite, args.workers, args.batch_size)


if __name__ == "__main__":
    main()
