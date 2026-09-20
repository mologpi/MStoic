"""
Molecular Encoding Generation Script
=====================================

Generates pre-computed molecular encodings (e.g. CDDD) for molecules.

This is designed to be a drop-in replacement for ``generate_triple_fingerprints.py``
with respect to file layout and CLI conventions, while supporting arbitrary
encoder backends via the adapter layer in ``src.data.molecular_encoders``.

Usage:
    # CDDD encoding (default)
    python generate_molecular_encodings.py --db-path data/database/spectra.db \
        --output-dir data/processed/molecular-encodings/cddd \
        --encoder-type cddd --model-dir data/cddd-checkpoints

    # From molecule list file
    python generate_molecular_encodings.py --mol-list data/molecules.txt \
        --output-dir data/processed/molecular-encodings/cddd

    # Parallel processing (multi-process for I/O; CDDD itself is single-thread)
    python generate_molecular_encodings.py --db-path data/database/spectra.db \
        --output-dir data/processed/molecular-encodings/cddd --workers 4
"""

import argparse
import json
import os
import pickle
import sqlite3
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import numpy as np

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.molecular_encoders import (
    BaseMolecularEncoder,
    CDDDMolecularEncoder,
    canonicalize_smiles,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_molecules_from_db(
    db_path: str,
    batch_size: int = 1000,
    offset: int = 0,
    limit: Optional[int] = None,
    id_range: Optional[Tuple[int, int]] = None,
) -> Iterator[Tuple[int, str]]:
    """Iterate over molecules from database.

    Yields:
        Tuples of (molecule_id, smiles)
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    where_clauses = []
    params = []

    if id_range is not None:
        where_clauses.append("id >= ? AND id < ?")
        params.extend(id_range)

    where_sql = ""
    if where_clauses:
        where_sql = "WHERE " + " AND ".join(where_clauses)

    count_sql = f"SELECT COUNT(*) FROM molecules {where_sql}"
    cursor.execute(count_sql, params)
    total = cursor.fetchone()[0]

    if limit is not None:
        total = min(total, limit)

    fetched = 0
    skip = offset
    while fetched < total:
        batch_limit = min(batch_size, total - fetched)
        sql = f"""
            SELECT id, smiles FROM molecules
            {where_sql}
            ORDER BY id
            LIMIT ? OFFSET ?
        """
        cursor.execute(sql, params + [batch_limit, skip])
        rows = cursor.fetchall()

        if not rows:
            break

        for row in rows:
            yield row
            fetched += 1
            if limit is not None and fetched >= limit:
                break

        skip += batch_size
        if len(rows) < batch_limit:
            break

    conn.close()


def get_molecules_from_file(
    file_path: str,
    id_col: int = 0,
    smiles_col: int = 1,
    delimiter: str = ',',
    header: bool = True,
) -> Iterator[Tuple[int, str]]:
    """Iterate over molecules from a text file.

    Expected format: id,smiles (one molecule per line)
    """
    with open(file_path, 'r') as f:
        if header:
            f.readline()

        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(delimiter)
            if len(parts) <= max(id_col, smiles_col):
                continue
            try:
                mol_id = int(parts[id_col])
                smiles = parts[smiles_col]
                yield mol_id, smiles
            except (ValueError, IndexError):
                continue


def get_subdir_for_id(mol_id: int, split_size: int) -> str:
    """Get subdirectory name for a molecule ID based on split size."""
    subdir_num = (mol_id - 1) // split_size + 1
    return f"{subdir_num:04d}"


def save_encoding(
    encoding: np.ndarray,
    output_dir: Path,
    mol_id: int,
    split_size: Optional[int] = None,
) -> None:
    """Save encoding to pickle file."""
    if split_size is not None:
        subdir = output_dir / get_subdir_for_id(mol_id, split_size)
        subdir.mkdir(parents=True, exist_ok=True)
        file_path = subdir / f"{mol_id}.pkl"
    else:
        file_path = output_dir / f"{mol_id}.pkl"

    with open(file_path, 'wb') as f:
        pickle.dump(encoding, f)


# ---------------------------------------------------------------------------
# Worker process
# ---------------------------------------------------------------------------

class EncoderWorker:
    """Picklable worker that initialises the encoder in each subprocess."""

    def __init__(self, encoder_type: str, model_dir: str, device: str):
        self.encoder_type = encoder_type
        self.model_dir = model_dir
        self.device = device
        self._encoder = None

    def _get_encoder(self) -> BaseMolecularEncoder:
        if self._encoder is None:
            if self.encoder_type == 'cddd':
                self._encoder = CDDDMolecularEncoder(
                    model_dir=self.model_dir,
                    device=self.device,
                )
            else:
                raise ValueError(f"Unknown encoder_type: {self.encoder_type}")
        return self._encoder

    def __call__(
        self,
        batch: List[Tuple[int, str]],
    ) -> List[Tuple[int, np.ndarray, bool]]:
        """Process a batch of (mol_id, smiles) and return encodings.

        Returns:
            List of (mol_id, encoding_array, error_flag) tuples.
        """
        encoder = self._get_encoder()
        results = []

        # Canonicalize all SMILES first
        canonical_smiles = []
        for mol_id, smiles in batch:
            cs = canonicalize_smiles(smiles, remove_chirality=True)
            if cs is None:
                results.append((mol_id, None, True))  # mark error
                canonical_smiles.append(None)
            else:
                results.append((mol_id, None, False))  # placeholder
                canonical_smiles.append(cs)

        # Collect valid indices for batch encoding
        valid_indices = [i for i, cs in enumerate(canonical_smiles) if cs is not None]
        valid_smiles = [canonical_smiles[i] for i in valid_indices]

        if valid_smiles:
            try:
                embeddings = encoder.encode(valid_smiles)
            except Exception as e:
                warnings.warn(f"Batch encoding failed: {e}")
                embeddings = None

            for idx_in_valid, global_idx in enumerate(valid_indices):
                mol_id = batch[global_idx][0]
                if embeddings is not None:
                    emb = embeddings[idx_in_valid]
                else:
                    emb = np.zeros(encoder.output_dim, dtype=np.float32)
                    results[global_idx] = (mol_id, emb, True)
                    continue
                results[global_idx] = (mol_id, emb, False)

        # Fill in errors for invalid SMILES
        final_results = []
        for mol_id, emb, error in results:
            if emb is None:
                emb = np.zeros(encoder.output_dim, dtype=np.float32)
                error = True
            final_results.append((mol_id, emb, error))

        return final_results


def process_parallel(
    batch: List[Tuple[int, str]],
    worker: EncoderWorker,
    workers: int,
) -> List[Tuple[int, np.ndarray, bool]]:
    """Process molecules in parallel using multiple workers."""
    results = []
    sub_batch_size = max(1, len(batch) // workers)
    sub_batches = []
    for i in range(0, len(batch), sub_batch_size):
        sub_batches.append(batch[i:i + sub_batch_size])

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(worker, sub_batch)
            for sub_batch in sub_batches
        ]

        for future in as_completed(futures):
            try:
                sub_results = future.result()
                results.extend(sub_results)
            except Exception as e:
                print(f"Worker error: {e}")

    return results


# ---------------------------------------------------------------------------
# Main generation function
# ---------------------------------------------------------------------------

def generate_encodings(
    db_path: Optional[str] = None,
    mol_list_path: Optional[str] = None,
    output_dir: str = "molecular-encodings",
    split_size: Optional[int] = None,
    workers: int = 1,
    batch_size: int = 500,
    encoder_type: str = "cddd",
    model_dir: str = "./data/cddd-checkpoints",
    device: str = "cpu",
    id_range: Optional[Tuple[int, int]] = None,
    limit: Optional[int] = None,
    skip_existing: bool = True,
    progress_interval: int = 1000,
) -> dict:
    """Generate molecular encodings for molecules.

    Args:
        db_path: Path to SQLite database
        mol_list_path: Path to molecule list file
        output_dir: Output directory
        split_size: Split molecules into subdirectories
        workers: Number of parallel workers
        batch_size: Processing batch size
        encoder_type: Encoder type (currently only 'cddd')
        model_dir: Model checkpoint directory (for CDDD)
        device: 'cpu' or 'cuda'
        id_range: Process only molecules in id range [start, end)
        limit: Maximum molecules to process
        skip_existing: Skip existing files
        progress_interval: Print progress every N molecules

    Returns:
        Dictionary with generation statistics
    """
    if db_path is None and mol_list_path is None:
        raise ValueError("Either --db-path or --mol-list must be specified")
    if db_path is not None and mol_list_path is not None:
        raise ValueError("Only one of --db-path or --mol-list can be specified")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Probe encoder for output dimension (single-process init)
    if encoder_type == 'cddd':
        probe_encoder = CDDDMolecularEncoder(model_dir=model_dir, device=device)
        output_dim = probe_encoder.output_dim
    else:
        raise ValueError(f"Unknown encoder_type: {encoder_type}")

    # Save config for reference
    config_path = output_path / 'molecular_encoding_config.json'
    config_info = {
        'encoder_type': encoder_type,
        'dimension': output_dim,
        'output_type': 'continuous',
        'model_dir': str(model_dir),
        'device': device,
        'smiles_canonical': True,
        'isomeric': False,
        'split_size': split_size,
    }
    with open(config_path, 'w') as f:
        json.dump(config_info, f, indent=2)

    # Get molecule iterator
    if db_path:
        mol_iter = get_molecules_from_db(
            db_path, batch_size=batch_size * workers, limit=limit, id_range=id_range
        )
    else:
        mol_iter = get_molecules_from_file(mol_list_path)

    stats = {
        'total': 0,
        'success': 0,
        'errors': 0,
        'skipped': 0,
        'start_id': None,
        'end_id': None,
    }
    error_ids = []

    batch = []
    worker = EncoderWorker(encoder_type=encoder_type, model_dir=model_dir, device=device)

    for mol_id, smiles in mol_iter:
        if skip_existing:
            if split_size:
                subdir = output_path / get_subdir_for_id(mol_id, split_size)
            else:
                subdir = output_path
            if (subdir / f"{mol_id}.pkl").exists():
                stats['skipped'] += 1
                continue

        batch.append((mol_id, smiles))

        if len(batch) >= batch_size * workers:
            if workers > 1:
                results = process_parallel(batch, worker, workers)
            else:
                results = worker(batch)

            for r_mol_id, emb, error in results:
                save_encoding(emb, output_path, r_mol_id, split_size)
                stats['total'] += 1
                if error:
                    stats['errors'] += 1
                    error_ids.append(r_mol_id)
                else:
                    stats['success'] += 1

                if stats['total'] % progress_interval == 0:
                    print(
                        f"Processed {stats['total']} molecules "
                        f"(success={stats['success']}, errors={stats['errors']}, "
                        f"skipped={stats['skipped']})"
                    )

                if stats['start_id'] is None:
                    stats['start_id'] = r_mol_id
                stats['end_id'] = r_mol_id

            batch = []

    # Process remaining
    if batch:
        if workers > 1:
            results = process_parallel(batch, worker, workers)
        else:
            results = worker(batch)

        for r_mol_id, emb, error in results:
            save_encoding(emb, output_path, r_mol_id, split_size)
            stats['total'] += 1
            if error:
                stats['errors'] += 1
                error_ids.append(r_mol_id)
            else:
                stats['success'] += 1
            if stats['start_id'] is None:
                stats['start_id'] = r_mol_id
            stats['end_id'] = r_mol_id

    if error_ids:
        error_ids_path = output_path / 'error_molecule_ids.json'
        with open(error_ids_path, 'w') as f:
            json.dump(sorted(error_ids), f)
        print(f"  Error molecule IDs saved to: {error_ids_path}")

    print(f"\nMolecular encoding generation complete:")
    print(f"  Total processed: {stats['total']}")
    print(f"  Success: {stats['success']}")
    print(f"  Errors: {stats['errors']}")
    print(f"  Skipped (existing): {stats['skipped']}")
    print(f"  Molecule ID range: {stats['start_id']} - {stats['end_id']}")
    print(f"  Encoding dimension: {output_dim}")
    print(f"  Output directory: {output_path}")

    return stats


def verify_encodings(
    output_dir: str,
    num_samples: int = 10,
) -> dict:
    """Verify generated encodings by sampling."""
    output_path = Path(output_dir)
    config_path = output_path / 'molecular_encoding_config.json'

    if not config_path.exists():
        return {'error': 'Config file not found'}

    with open(config_path, 'r') as f:
        config_info = json.load(f)

    pkl_files = sorted(output_path.rglob('*.pkl'))[:num_samples]
    if not pkl_files:
        return {'error': 'No encoding files found'}

    results = {
        'samples_verified': 0,
        'dimension_match': True,
        'dimension': config_info['dimension'],
    }

    for pkl_file in pkl_files:
        with open(pkl_file, 'rb') as f:
            emb = pickle.load(f)

        if len(emb) != config_info['dimension']:
            results['dimension_match'] = False
            continue

        if np.all(np.isfinite(emb)):
            results['samples_verified'] += 1

    print(f"\nVerification results:")
    print(f"  Samples verified: {results['samples_verified']}/{len(pkl_files)}")
    print(f"  Dimension match: {results['dimension_match']}")
    print(f"  Expected dimension: {config_info['dimension']}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Generate molecular encodings (e.g. CDDD) for molecules",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    input_group = parser.add_argument_group('Input (mutually exclusive)')
    input_group.add_argument('--db-path', type=str, help='Path to SQLite database')
    input_group.add_argument('--mol-list', type=str, help='Path to molecule list file')

    parser.add_argument('--output-dir', type=str, default='molecular-encodings',
                        help='Output directory')
    parser.add_argument('--split', type=int, default=None,
                        help='Split molecules into subdirectories')
    parser.add_argument('--workers', type=int, default=1,
                        help='Number of parallel workers')
    parser.add_argument('--batch-size', type=int, default=500,
                        help='Batch size for encoding')
    parser.add_argument('--encoder-type', type=str, default='cddd',
                        choices=['cddd'],
                        help='Encoder type')
    parser.add_argument('--model-dir', type=str, default='./data/cddd-checkpoints',
                        help='Model checkpoint directory')
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cpu', 'cuda'],
                        help='Device for encoding')
    parser.add_argument('--id-range', type=str, default=None,
                        help='Process molecules in range start:end')
    parser.add_argument('--limit', type=int, default=None,
                        help='Maximum molecules to process')
    parser.add_argument('--no-skip-existing', action='store_true',
                        help='Reprocess existing files')
    parser.add_argument('--verify', action='store_true',
                        help='Verify generated encodings')
    parser.add_argument('--num-samples', type=int, default=10,
                        help='Samples for verification')

    args = parser.parse_args()

    id_range = None
    if args.id_range:
        parts = args.id_range.split(':')
        if len(parts) == 2:
            id_range = (int(parts[0]), int(parts[1]))

    if args.verify:
        verify_encodings(args.output_dir, args.num_samples)
        return

    generate_encodings(
        db_path=args.db_path,
        mol_list_path=args.mol_list,
        output_dir=args.output_dir,
        split_size=args.split,
        workers=args.workers,
        batch_size=args.batch_size,
        encoder_type=args.encoder_type,
        model_dir=args.model_dir,
        device=args.device,
        id_range=id_range,
        limit=args.limit,
        skip_existing=not args.no_skip_existing,
    )


if __name__ == '__main__':
    main()
