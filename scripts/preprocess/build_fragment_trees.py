"""
Build MAGMa fragmentation trees for MS2 spectra in a SQLite database.

Reads spectra + associated molecule SMILES from the database, builds a
fragmentation tree for each spectrum using magma.fragmentation_tree, and
saves the result as a JSON file on disk.

Build and ingest are intentionally separated so that:
- Already-built trees can be re-ingested into different database versions
- Expensive compute only runs once
- Failed builds are recorded without touching the database

File naming: {output_dir}/{source}__{safe_id}.json
  where safe_id is the original_id with non-alphanumeric chars replaced by '_'

Usage:
    python build_fragment_trees.py --db data/database/casmi-2022.db \\
        --output-dir data/fragment_trees --workers 4
"""

import argparse
import json
import os
import re
import sqlite3
import sys
import time
import traceback
from multiprocessing import Pool, cpu_count
from pathlib import Path


def sanitize_id(original_id: str) -> str:
    """Replace path-unsafe characters with underscores."""
    return re.sub(r"[^A-Za-z0-9\-.]", "_", str(original_id))


def make_filename(source: str, original_id: str) -> str:
    return f"{source}__{sanitize_id(original_id)}.json"


def adduct_to_ionisation_mode(ion_mode: str, adduct: str) -> int:
    """Convert ion_mode string to magma ionisation_mode integer (1/-1)."""
    if ion_mode:
        if ion_mode.lower() in ("positive", "pos", "+"):
            return 1
        if ion_mode.lower() in ("negative", "neg", "-"):
            return -1
    # Fallback: infer from adduct string
    if adduct:
        if "-" in adduct and "+" not in adduct.replace("[M+", ""):
            return -1
    return 1


def _worker(args):
    """Worker function executed in each subprocess."""
    (
        spectrum_id,
        source,
        original_id,
        smiles,
        peaks_json,
        precursor_mz,
        adduct,
        ion_mode,
        output_path,
        max_broken_bonds,
        max_water_losses,
        mz_ppm,
        mz_abs,
    ) = args

    # Skip if output already exists (checked inside worker for race-free logic)
    if os.path.exists(output_path):
        return "skipped"

    result = {
        "version": 1,
        "source": source,
        "original_id": original_id,
        "smiles": smiles,
        "adduct": adduct,
        "ion_mode": ion_mode,
        "status": "ok",
        "error": None,
        "tree": None,
    }

    try:
        from magma.fragmentation_tree import build_fragmentation_tree

        peaks = [(float(p[0]), float(p[1])) for p in json.loads(peaks_json)]
        if not peaks:
            raise ValueError("Empty spectrum")

        ionisation_mode = adduct_to_ionisation_mode(ion_mode, adduct)

        tree = build_fragmentation_tree(
            smiles=smiles,
            spectrum=peaks,
            precursor_mz=float(precursor_mz) if precursor_mz else None,
            max_broken_bonds=max_broken_bonds,
            max_water_losses=max_water_losses,
            mz_precision=mz_ppm,
            mz_precision_abs=mz_abs,
            ionisation_mode=ionisation_mode,
        )
        result["tree"] = tree.to_dict()

    except Exception as e:
        result["status"] = "error"
        result["error"] = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"

    # Write atomically via a temp file
    tmp_path = output_path + ".tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False)
        os.replace(tmp_path, output_path)
    except Exception as e:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        return f"write_error: {e}"

    return result["status"]  # "ok" or "error"


def collect_tasks(db_path: Path, output_dir: Path, skip_existing: bool, limit: int):
    """Query DB and build list of worker argument tuples."""
    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    cur = con.cursor()

    query = """
        SELECT
            s.id        AS spectrum_id,
            s.source    AS source,
            s.original_id,
            m.smiles,
            s.peaks_json,
            s.precursor_mz,
            s.adduct,
            s.ion_mode
        FROM spectra s
        JOIN molecules m ON s.molecule_id = m.id
        WHERE s.ms_level = 2
          AND m.smiles IS NOT NULL
          AND m.smiles != ''
          AND s.peaks_json IS NOT NULL
    """
    if limit:
        query += f" LIMIT {int(limit)}"

    cur.execute(query)
    rows = cur.fetchall()
    con.close()

    tasks = []
    for row in rows:
        fname = make_filename(row["source"], row["original_id"])
        out_path = str(output_dir / fname)
        if skip_existing and os.path.exists(out_path):
            continue
        tasks.append((
            row["spectrum_id"],
            row["source"],
            row["original_id"],
            row["smiles"],
            row["peaks_json"],
            row["precursor_mz"],
            row["adduct"],
            row["ion_mode"],
            out_path,
            None,   # filled below with config values
            None,
            None,
            None,
        ))
    return tasks, len(rows)


def build_for_db(db_path: Path, output_dir: Path, cfg: argparse.Namespace):
    """Build fragmentation trees for one database file."""
    print(f"\n[DB] {db_path}")
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks_raw, total_in_db = collect_tasks(db_path, output_dir, cfg.skip_existing, cfg.limit)
    # Inject config values into each task tuple
    tasks = [
        t[:9] + (cfg.max_bonds, cfg.max_water_losses, cfg.mz_ppm, cfg.mz_abs)
        for t in tasks_raw
    ]

    skipped = total_in_db - len(tasks)
    print(f"  Total MS2 spectra with SMILES: {total_in_db}")
    print(f"  Skipped (file exists): {skipped}")
    print(f"  To process: {len(tasks)}")

    if not tasks:
        return

    workers = min(cfg.workers, len(tasks))
    counts = {"ok": 0, "error": 0, "write_error": 0}
    t0 = time.time()

    with Pool(processes=workers) as pool:
        for i, status in enumerate(pool.imap_unordered(_worker, tasks, chunksize=4), 1):
            if status == "skipped":
                skipped += 1
            elif status.startswith("write_error"):
                counts["write_error"] += 1
            elif status == "ok":
                counts["ok"] += 1
            else:
                counts["error"] += 1

            if i % 100 == 0 or i == len(tasks):
                elapsed = time.time() - t0
                rate = i / elapsed if elapsed > 0 else 0
                print(
                    f"  [{i}/{len(tasks)}] ok={counts['ok']} err={counts['error']} "
                    f"rate={rate:.1f}/s eta={((len(tasks)-i)/rate):.0f}s"
                    if rate > 0 else
                    f"  [{i}/{len(tasks)}] ok={counts['ok']} err={counts['error']}"
                )

    elapsed = time.time() - t0
    print(
        f"  Done in {elapsed:.1f}s — ok={counts['ok']} error={counts['error']} "
        f"write_error={counts['write_error']} skipped={skipped}"
    )


def find_db_files(db_arg: str):
    """Return list of .db file paths from a single file or directory."""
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
        description="Build MAGMa fragmentation trees for MS2 spectra"
    )
    parser.add_argument("--db", required=True, help="SQLite .db file or directory of .db files")
    parser.add_argument("--output-dir", required=True, help="Directory to write JSON tree files")
    parser.add_argument("--max-bonds", type=int, default=3, help="Max bond breaks (default: 3)")
    parser.add_argument("--max-water-losses", type=int, default=1, help="Max water losses (default: 1)")
    parser.add_argument("--mz-ppm", type=float, default=10.0, help="m/z tolerance in ppm (default: 10)")
    parser.add_argument("--mz-abs", type=float, default=0.01, help="Absolute m/z tolerance in Da (default: 0.01)")
    parser.add_argument("--skip-existing", action="store_true", default=True,
                        help="Skip spectra whose output JSON already exists (default: True)")
    parser.add_argument("--no-skip-existing", dest="skip_existing", action="store_false",
                        help="Reprocess all spectra even if output file exists")
    parser.add_argument("--workers", type=int, default=max(1, cpu_count() - 1),
                        help="Number of parallel worker processes")
    parser.add_argument("--limit", type=int, default=0,
                        help="Only process first N spectra per DB (0 = all, for debugging)")
    args = parser.parse_args()

    db_files = find_db_files(args.db)
    output_dir = Path(args.output_dir)

    print(f"MAGMa Fragment Tree Builder")
    print(f"  DB(s)       : {[str(f) for f in db_files]}")
    print(f"  Output dir  : {output_dir}")
    print(f"  Workers     : {args.workers}")
    print(f"  Max bonds   : {args.max_bonds}")
    print(f"  m/z ppm     : {args.mz_ppm}")
    print(f"  Skip exist  : {args.skip_existing}")

    for db_path in db_files:
        build_for_db(db_path, output_dir, args)


if __name__ == "__main__":
    main()
