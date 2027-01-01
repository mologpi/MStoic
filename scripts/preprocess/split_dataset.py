"""
Dataset Splitting Script
========================

Randomly splits molecules into train/test groups and marks them in the database.

Input premise and grouping units (--group-by):
    - Default `--group-by molecule_id` assumes the input database has already been
      standardized (two-dimensional molecular structures) and deduplicated during
      ingestion so that each molecule_id corresponds to one molecular identity.
      In this pipeline, molecule_id assignment used InChIKey block lookup followed
      by RDKit structural verification (inchi->Mol, mutual substructure match), which
      also guards against InChIKey hash/key collisions by not merging non-equivalent
      structures sharing a hash. Splitting by these collision-checked molecule_ids
      therefore keeps molecular structures on one side while avoiding collisions.
    - Optional `--group-by inchikey1` groups by the first InChIKey block directly for
      external/unstandardized databases. Note: grouping solely by the first InChIKey
      block hash does NOT perform collision verification and merges records that share
      the connectivity hash (e.g., protonation variants).
    - Deterministic behaviour: candidate group keys are read with explicit ORDER BY
      and shuffled with a local random.Random(seed) generator.

IMPORTANT for reproducing the published models:
    Reproduction of the reported model checkpoints requires using the frozen `is_test`
    split column in the released database as distributed, NOT re-running this script.
    Re-running with --force overwrites `is_test` flags in place.

Usage:
    # Random split with default 10% test, seed 42, molecule_id grouping
    python scripts/preprocess/split_dataset.py --db path/to.db --test-ratio 0.1

    # Group directly by first InChIKey block (for external unstandardized databases)
    python scripts/preprocess/split_dataset.py --db path/to.db --group-by inchikey1

    # Preview split without writing
    python scripts/preprocess/split_dataset.py --db path/to.db --dry-run
"""

import argparse
import random
import sqlite3
from pathlib import Path
from typing import List, Sequence, Set, Tuple, Union

GroupKey = Union[int, str]


def _chunks(seq: Sequence, size: int = 5000) -> List[Sequence]:
    return [seq[i:i + size] for i in range(0, len(seq), size)]


def get_split_groups(db_path: Path, group_by: str = 'molecule_id') -> List[GroupKey]:
    """Get deterministic ordered group keys with at least one MS2 spectrum."""
    if group_by not in ('molecule_id', 'inchikey1'):
        raise ValueError(f"Unsupported group_by: {group_by}")
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()
    if group_by == 'molecule_id':
        cur.execute("""
            SELECT DISTINCT molecule_id
            FROM spectra
            WHERE ms_level = 2 AND molecule_id IS NOT NULL
            ORDER BY molecule_id
        """)
    else:
        cur.execute("""
            SELECT DISTINCT m.inchikey1
            FROM spectra s
            JOIN molecules m ON s.molecule_id = m.id
            WHERE s.ms_level = 2 AND m.inchikey1 IS NOT NULL AND m.inchikey1 != ''
            ORDER BY m.inchikey1
        """)
    keys = [row[0] for row in cur.fetchall()]
    con.close()
    return keys


def get_test_molecule_ids(db_path: Path) -> Set[int]:
    """Get molecule IDs already marked as test (have spectra with is_test=1)."""
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()
    cur.execute("SELECT DISTINCT molecule_id FROM spectra WHERE is_test = 1")
    ids = {row[0] for row in cur.fetchall()}
    con.close()
    return ids


def split_groups(group_keys: List[GroupKey], test_ratio: float, seed: int) -> Tuple[Set[GroupKey], Set[GroupKey]]:
    """Randomly split ordered group keys into train and test sets deterministically."""
    rng = random.Random(seed)
    keys_copy = list(group_keys)
    rng.shuffle(keys_copy)

    n_test = int(len(keys_copy) * test_ratio)
    return set(keys_copy[n_test:]), set(keys_copy[:n_test])


def _test_molecule_id_list(cur, test_keys: Set[GroupKey], group_by: str) -> List[int]:
    """Resolve test group keys to a sorted list of distinct molecule_id values."""
    mol_ids = set()
    keys = sorted(test_keys, key=lambda x: str(x))
    for batch in _chunks(keys, 5000):
        ph = ','.join('?' * len(batch))
        if group_by == 'molecule_id':
            cur.execute(f"SELECT DISTINCT molecule_id FROM spectra WHERE molecule_id IN ({ph})", list(batch))
        else:
            cur.execute(
                f"SELECT DISTINCT molecule_id FROM spectra WHERE molecule_id IN (SELECT id FROM molecules WHERE inchikey1 IN ({ph}))",
                list(batch),
            )
        mol_ids.update(r[0] for r in cur.fetchall() if r[0] is not None)
    return sorted(mol_ids)


def mark_spectra_test(
    db_path: Path,
    test_keys: Set[GroupKey],
    group_by: str = 'molecule_id',
    dry_run: bool = False,
) -> Tuple[int, int]:
    """Mark is_test=1 for spectra belonging to test group keys (or preview counts)."""
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()

    test_mol_ids = _test_molecule_id_list(cur, test_keys, group_by)
    cur.execute("SELECT COUNT(*) FROM spectra")
    total_spectra = cur.fetchone()[0]

    n_test = 0
    for batch in _chunks(test_mol_ids, 5000):
        ph = ','.join('?' * len(batch))
        cur.execute(f"SELECT COUNT(*) FROM spectra WHERE molecule_id IN ({ph})", list(batch))
        n_test += cur.fetchone()[0]
    n_train = total_spectra - n_test

    if not dry_run:
        cur.execute("UPDATE spectra SET is_test = 0")
        for batch in _chunks(test_mol_ids, 5000):
            ph = ','.join('?' * len(batch))
            cur.execute(f"UPDATE spectra SET is_test = 1 WHERE molecule_id IN ({ph})", list(batch))
        con.commit()

    con.close()
    return n_test, n_train


def main():
    parser = argparse.ArgumentParser(description="Split dataset into train/test")
    parser.add_argument('--db', type=str, default='data/database/spectraverse-with-anchor.db', help='Path to SQLite database')
    parser.add_argument('--test-ratio', type=float, default=0.1, help='Fraction for test set (default: 0.1)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')
    parser.add_argument(
        '--group-by', choices=['molecule_id', 'inchikey1'], default='molecule_id',
        help=(
            "Grouping unit: 'molecule_id' (default; collision-checked molecular identifiers, "
            "assumes 2D-standardized and structure-verified input database) or 'inchikey1' "
            "(first InChIKey block for external unstandardized databases; hash alone has no "
            "collision verification)"
        ),
    )
    parser.add_argument('--force', action='store_true', help='Force re-split even if is_test already marked')
    parser.add_argument('--dry-run', action='store_true', help='Preview split without writing to database')
    args = parser.parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        print(f"Error: Database not found: {db_path}")
        return

    existing_test_ids = get_test_molecule_ids(db_path)
    if existing_test_ids and not args.force:
        print(f"Warning: Database already has test molecules ({len(existing_test_ids)})")
        print("Use --force to re-split, or reproduce models using the database's frozen is_test flags")
        return

    print(f"Loading groups (--group-by {args.group_by})...")
    all_groups = get_split_groups(db_path, args.group_by)
    print(f"Total groups with MS2: {len(all_groups)}")

    if args.dry_run:
        print(f"\nDry run - would split with seed={args.seed}, test_ratio={args.test_ratio}")

    print(f"\nSplitting (seed={args.seed}, test_ratio={args.test_ratio}, group_by={args.group_by})...")
    train_groups, test_groups = split_groups(all_groups, args.test_ratio, args.seed)
    print(f"  Train groups: {len(train_groups)}")
    print(f"  Test groups: {len(test_groups)}")

    print("\nMarking spectra...")
    n_test, n_train = mark_spectra_test(db_path, test_groups, group_by=args.group_by, dry_run=args.dry_run)
    if args.dry_run:
        print(f"  Would mark {n_test} spectra as test")
        print(f"  Would mark {n_train} spectra as train")
    else:
        print(f"  Marked {n_test} spectra as test")
        print(f"  Marked {n_train} spectra as train")


if __name__ == '__main__':
    main()
