"""
Dataset Splitting Script
========================

Randomly splits molecules into train/test sets and marks them in the database.

Usage:
    # Random split with default 10% test, seed 42
    python scripts/preprocess/split_dataset.py \
        --db data/database/spectraverse-with-anchor.db \
        --test-ratio 0.1

    # Custom seed and test ratio
    python scripts/preprocess/split_dataset.py \
        --db data/database/spectraverse-with-anchor.db \
        --test-ratio 0.2 --seed 123

    # Force re-split (overwrite existing)
    python scripts/preprocess/split_dataset.py \
        --db data/database/spectraverse-with-anchor.db \
        --force

    # Preview split without writing
    python scripts/preprocess/split_dataset.py \
        --db data/database/spectraverse-with-anchor.db \
        --dry-run
"""

import argparse
import random
import sqlite3
from pathlib import Path
from typing import List, Optional, Set, Tuple


def get_molecule_ids(db_path: Path) -> List[int]:
    """Get all molecule IDs that have at least one MS2 spectrum."""
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()

    cur.execute("""
        SELECT DISTINCT molecule_id
        FROM spectra
        WHERE ms_level = 2
          AND molecule_id IS NOT NULL
    """)

    mol_ids = [row[0] for row in cur.fetchall()]
    con.close()
    return mol_ids


def get_test_molecule_ids(db_path: Path) -> Set[int]:
    """Get molecule IDs already marked as test (have spectra with is_test=1)."""
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()

    cur.execute("""
        SELECT DISTINCT molecule_id
        FROM spectra
        WHERE is_test = 1
    """)

    test_mol_ids = {row[0] for row in cur.fetchall()}
    con.close()
    return test_mol_ids


def split_molecules(
    molecule_ids: List[int],
    test_ratio: float,
    seed: int
) -> Tuple[List[int], List[int]]:
    """
    Randomly split molecules into train and test sets.

    Args:
        molecule_ids: List of molecule IDs
        test_ratio: Fraction for test set
        seed: Random seed

    Returns:
        Tuple of (train_mol_ids, test_mol_ids)
    """
    random.seed(seed)

    mol_ids_copy = molecule_ids.copy()
    random.shuffle(mol_ids_copy)

    n_test = int(len(mol_ids_copy) * test_ratio)
    test_mol_ids = set(mol_ids_copy[:n_test])
    train_mol_ids = set(mol_ids_copy[n_test:])

    return train_mol_ids, test_mol_ids


def mark_spectra_test(
    db_path: Path,
    test_mol_ids: Set[int],
    dry_run: bool = False
) -> Tuple[int, int]:
    """
    Mark spectra as test based on molecule IDs.

    Sets is_test=1 for spectra whose molecule_id is in test_mol_ids.

    Args:
        db_path: Path to database
        test_mol_ids: Set of molecule IDs for test
        dry_run: If True, don't actually write to database

    Returns:
        Tuple of (num_marked_test, num_marked_train)
    """
    if dry_run:
        con = sqlite3.connect(str(db_path))
        cur = con.cursor()

        cur.execute("SELECT COUNT(*) FROM spectra WHERE molecule_id IN ({})".format(
            ','.join('?' * len(test_mol_ids))
        ), list(test_mol_ids))
        n_test = cur.fetchone()[0]

        cur.execute("SELECT COUNT(*) FROM spectra WHERE molecule_id NOT IN ({})".format(
            ','.join('?' * len(test_mol_ids))
        ), list(test_mol_ids))
        n_train = cur.fetchone()[0]

        con.close()
        return n_test, n_train

    con = sqlite3.connect(str(db_path))
    cur = con.cursor()

    # Set all to train first (reset)
    cur.execute("UPDATE spectra SET is_test = 0")

    # Mark test spectra
    if test_mol_ids:
        placeholders = ','.join('?' * len(test_mol_ids))
        cur.execute(f"""
            UPDATE spectra
            SET is_test = 1
            WHERE molecule_id IN ({placeholders})
        """, list(test_mol_ids))

    n_test = cur.rowcount

    con.commit()

    # Count train
    cur.execute("SELECT COUNT(*) FROM spectra WHERE is_test = 0")
    n_train = cur.fetchone()[0]

    con.close()

    return n_test, n_train


def main():
    parser = argparse.ArgumentParser(description="Split dataset into train/test")
    parser.add_argument(
        '--db',
        type=str,
        default='data/database/spectraverse-with-anchor.db',
        help='Path to SQLite database'
    )
    parser.add_argument(
        '--test-ratio',
        type=float,
        default=0.1,
        help='Fraction of molecules for test set (default: 0.1)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed (default: 42)'
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help='Force re-split even if is_test already marked'
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Preview split without writing to database'
    )
    args = parser.parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        print(f"Error: Database not found: {db_path}")
        return

    # Get existing test molecule IDs
    existing_test_ids = get_test_molecule_ids(db_path)

    if existing_test_ids and not args.force:
        print(f"Warning: Database already has test molecules ({len(existing_test_ids)})")
        print("Use --force to re-split")
        return

    # Get all molecule IDs with MS2 spectra
    print("Loading molecule IDs...")
    all_mol_ids = get_molecule_ids(db_path)
    print(f"Total molecules with MS2: {len(all_mol_ids)}")

    if args.dry_run:
        print(f"\nDry run - would split with seed={args.seed}, test_ratio={args.test_ratio}")

    # Split molecules
    print(f"\nSplitting (seed={args.seed}, test_ratio={args.test_ratio})...")
    train_mol_ids, test_mol_ids = split_molecules(all_mol_ids, args.test_ratio, args.seed)

    print(f"  Train molecules: {len(train_mol_ids)}")
    print(f"  Test molecules: {len(test_mol_ids)}")

    # Mark spectra
    print("\nMarking spectra...")
    n_test, n_train = mark_spectra_test(db_path, test_mol_ids, dry_run=args.dry_run)

    if args.dry_run:
        print(f"  Would mark {n_test} spectra as test")
        print(f"  Would mark {n_train} spectra as train")
    else:
        print(f"  Marked {n_test} spectra as test")
        print(f"  Marked {n_train} spectra as train")

        # Verify
        con = sqlite3.connect(str(db_path))
        cur = con.cursor()
        cur.execute("SELECT COUNT(*) FROM spectra WHERE is_test = 1")
        verify_test = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM spectra WHERE is_test = 0")
        verify_train = cur.fetchone()[0]
        con.close()
        print(f"\nVerification:")
        print(f"  is_test=1: {verify_test}")
        print(f"  is_test=0: {verify_train}")


if __name__ == '__main__':
    main()