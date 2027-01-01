"""
Spectrum Dataset for Mass Spectrometry Model
============================================

Loads spectra from SQLite database and returns structured tensors for model input/output.

Usage:
    dataset = SpectrumDataset(
        db_path="data/database/spectraverse-with-anchor.db",
        config_path="data/configs/dataset_config.json",
        split="train",
        max_peaks=500,
        fragment_cache_dir="data/processed/fragment-tree-cache",
        fingerprint_cache_dir="data/processed/fingerprints"
    )

    sample = dataset[0]
    # sample = {
    #     'mz': tensor shape (max_peaks,),
    #     'intensity': tensor shape (max_peaks,),
    #     'collision_energy': float,
    #     'ion_mode': int (0 or 1),
    #     'adduct_index': int,
    #     'precursor_mask': tensor shape (max_peaks,),
    #     'fingerprint': tensor shape (fp_dim,) or None,
    #     'atom_counts': tensor shape (max_peaks, num_atom_types) or None,
    #     'adduct_targets': tensor shape (max_peaks, num_adducts_frag) or None,
    #     'parent_targets': tensor shape (max_peaks, max_peaks) or None,
    #     'has_fragment_tree': bool,
    #     'has_fingerprint': bool,
    #     'has_adduct_known': bool,  # True if adduct is not Unknown
    #     'spectrum_id': int,
    #     'molecule_id': int,
    #     'num_peaks': int
    # }
"""

import json
import pickle
import re
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from .adduct_normalizer import normalize_adduct_ion, ion_mass_correction, ADDUCT_SYNONYMS


# ==============================================================================
# Adduct transformation for evaluation-time preprocessing
# ==============================================================================
# Maps untrained adduct forms to trained ones by transforming precursor m/z.
#
# Derivation for [nM + A]^{z+} → [M + B]^+:
#   old_mz = (n × mass(M) + mass(A)) / z
#   new_mz = mass(M) + mass(B)
#   → new_mz = (z/n) × old_mz + (mass(B) − mass(A)/n)
#   → factor = z/n,  offset = mass(B) − mass(A)/n
#
# Each entry:
#   factor, offset: new_mz = factor × old_mz + offset
#   target_adduct: the adduct string to replace with (must be in config)
#
# To add new mappings: compute factor & offset from the formula above,
# add an entry here, then re-run evaluate_model.py with
# --enable-adduct-transform.
#
# IMPORTANT: The dict keys must match the adduct strings as they appear in
# the database AFTER ADDUCT_SYNONYMS normalization (see adduct_normalizer.py).
# If the DB uses a variant spelling (e.g. '[M+2H]++'), add an entry to
# ADDUCT_SYNONYMS or duplicate the transform entry under both spellings.

_H_MASS = 1.00782503223
_NA_MASS = 22.98976928
_K_MASS = 38.96370668
_NH4_MASS = 14.003074 + 4 * _H_MASS  # 18.03437412892
_O_MASS = 15.99491462

ADDUCT_TRANSFORM = {
    # ── Multi-charge protonated → [M+H]+ ──
    '[M+2H]2+': {
        'factor': 2.0,
        'offset': _H_MASS - 2 * _H_MASS,           # = −H
        'target_adduct': '[M+H]+',
    },
    '[M+3H]3+': {
        'factor': 3.0,
        'offset': _H_MASS - 3 * _H_MASS,           # = −2H
        'target_adduct': '[M+H]+',
    },
    '[M+4H]4+': {
        'factor': 4.0,
        'offset': _H_MASS - 4 * _H_MASS,           # = −3H
        'target_adduct': '[M+H]+',
    },
    # ── Dimer → monomer [M+X]+ ──
    '[2M+H]+': {
        'factor': 0.5,
        'offset': _H_MASS - _H_MASS / 2,           # = +H/2
        'target_adduct': '[M+H]+',
    },
    '[2M+Na]+': {
        'factor': 0.5,
        'offset': _NA_MASS - _NA_MASS / 2,          # = +Na/2
        'target_adduct': '[M+Na]+',
    },
    '[2M+K]+': {
        'factor': 0.5,
        'offset': _K_MASS - _K_MASS / 2,            # = +K/2
        'target_adduct': '[M+K]+',
    },
    '[2M+NH4]+': {
        'factor': 0.5,
        'offset': _NH4_MASS - _NH4_MASS / 2,        # = +NH4/2
        'target_adduct': '[M+NH4]+',
    },
    # ── Multi-charge negative → [M-H]− ──
    '[M-2H]2-': {
        'factor': 2.0,
        'offset': -_H_MASS - (-2 * _H_MASS) / 1,   # = +H
        'target_adduct': '[M-H]-',
    },
    '[M-3H]3-': {
        'factor': 3.0,
        'offset': -_H_MASS - (-3 * _H_MASS) / 1,   # = +2H
        'target_adduct': '[M-H]-',
    },
    # ── Dimer negative → monomer [M-H]− ──
    '[2M-H]-': {
        'factor': 0.5,
        'offset': -_H_MASS - (-_H_MASS) / 2,        # = −H/2
        'target_adduct': '[M-H]-',
    },
    # ── Multi-charge sodium/potassium adduct → single charge ──
    '[M+Na]2+': {
        'factor': 2.0,
        'offset': _NA_MASS - _NA_MASS / 1,          # = 0
        'target_adduct': '[M+Na]+',
    },
    '[M+K]2+': {
        'factor': 2.0,
        'offset': _K_MASS - _K_MASS / 1,            # = 0
        'target_adduct': '[M+K]+',
    },
    #  ── Multiple charged ions──
    '[M-H+2Na]+': {
        'factor': 1,
        'offset': _H_MASS + _H_MASS - _NA_MASS * 2,        # = +2H-2Na
        'target_adduct': '[M+H]+',
    },
    #  ── Neutral Loss ──
    '[M+H-NH3]+': {
        'factor': 1,
        'offset': + _NH4_MASS - _H_MASS,        # = +NH3
        'target_adduct': '[M+H]+',
    },
    '[M+H-H2O]+': {
        'factor': 1,
        'offset': _H_MASS*2 + _O_MASS,        # = +H2O
        'target_adduct': '[M+H]+',
    },
    '[M+H-2H2O]+': {
        'factor': 1,
        'offset': _H_MASS*4 + _O_MASS*2,        # = +2H2O
        'target_adduct': '[M+H]+',
    },
    '[M+H-3H2O]+': {
        'factor': 1,
        'offset': _H_MASS*6 + _O_MASS*3,        # = +2H2O
        'target_adduct': '[M+H]+',
    },
    '[M-H-H2O]-': {
        'factor': 1,
        'offset': _H_MASS*2 + _O_MASS,        # = +H2O
        'target_adduct': '[M-H]-',
    },
    # ── isotopes ──
    '[M+H+2i]+': {
        'factor': 1,
        'offset': -1.997,                     # 2 neutron in average
        'target_adduct': '[M+H]+',
    },
}


class SpectrumDataset(Dataset):
    """
    PyTorch Dataset for mass spectrometry spectra.

    Supports:
    - Loading from SQLite database
    - Parallel loading with proper indexing
    - Missing data handling (fragment trees, fingerprints)
    - Train/test split
    """

    def __init__(
        self,
        db_path: Union[str, Path],
        config_path: Union[str, Path],
        split: str = "train",
        max_peaks: int = 500,
        fragment_cache_dir: Optional[Union[str, Path]] = None,
        use_fragment_cache: bool = False,  # True to use cache dir, False to use DB column
        fingerprint_cache_dir: Optional[Union[str, Path]] = None,
        test_molecule_ids: Optional[set] = None,
        intensity_normalization: str = 'base_peak',
        mz_jitter_ppm: float = 0.0,
        intensity_noise_ratio: float = 0.0,
        peak_dropout_prob: float = 0.0,
        peak_dropout_segments: str = None,
        edge_composition_threshold: float = 0.0,
        edge_peak_dropout_multiplier: float = 1.0,
        enable_adduct_transform: bool = False,
    ):
        """
        Initialize dataset.

        Args:
            db_path: Path to SQLite database
            config_path: Path to dataset config JSON
            split: "train" or "test"
            max_peaks: Maximum number of peaks per spectrum
            fragment_cache_dir: Directory containing fragment tree JSON files (optional)
            use_fragment_cache: If True, read from cache dir; if False, use DB column
            fingerprint_cache_dir: Directory containing fingerprint pickle files (optional)
            test_molecule_ids: Optional set of molecule IDs to use for train/test split.
                If provided, the split is determined by membership in this set rather
                than the is_test column in the database. This allows in-memory split
                without modifying the database.
            intensity_normalization: Intensity normalization strategy applied in __getitem__.
                'base_peak': divide by maximum intensity (standard for mass spectrometry).
                'tic': divide by total ion current (sum of all intensities).
                'none': no normalization (assume data is already normalized).
            mz_jitter_ppm: Maximum m/z jitter in ppm (parts per million). Applied as
                uniform multiplicative noise ``mz * (1 + U(-ppm, ppm) * 1e-6)``.
                Only applied during training (split='train'). Default 0 (disabled).
            intensity_noise_ratio: Maximum relative intensity noise. Applied as
                uniform multiplicative noise ``intensity * (1 + U(-ratio, ratio))``
                before base-peak normalization. Only applied during training.
                Default 0 (disabled).
            peak_dropout_prob: Per-peak dropout probability, intensity-weighted.
                For each non-precursor peak, dropout probability =
                ``prob * (1 - intensity/max_intensity)`` — stronger peaks
                (likely key fragments) have lower dropout chance. Dropped peaks
                have intensity set to 0. Applied during training only,
                before base-peak normalization. Default 0 (disabled).
            enable_adduct_transform: If True, maps untrained adduct forms (e.g.
                ``[M+2H]2+``, ``[2M+H]+``) to trained ones by transforming
                precursor m/z via the ADDUCT_TRANSFORM lookup table. Intended
                for evaluation only (not training). Default False.
        """
        self.db_path = Path(db_path)
        self.config_path = Path(config_path)
        self.split = split
        self.max_peaks = max_peaks
        self.fragment_cache_dir = Path(fragment_cache_dir) if fragment_cache_dir else None
        self.use_fragment_cache = use_fragment_cache
        self.fingerprint_cache_dir = Path(fingerprint_cache_dir) if fingerprint_cache_dir else None
        self.test_molecule_ids = test_molecule_ids
        self.intensity_normalization = intensity_normalization
        self.mz_jitter_ppm = mz_jitter_ppm
        self.intensity_noise_ratio = intensity_noise_ratio
        self.peak_dropout_prob = peak_dropout_prob
        self.edge_composition_threshold = edge_composition_threshold
        self.edge_peak_dropout_multiplier = edge_peak_dropout_multiplier
        self.enable_adduct_transform = enable_adduct_transform

        # Parse adaptive peak-dropout segments (e.g. "20:0.4,50:0.1")
        self._peak_dropout_segments = self._parse_dropout_segments(peak_dropout_segments)

        # Load config
        with open(self.config_path, 'r', encoding='utf-8') as f:
            self.config = json.load(f)

        # Build edge composition set for differentiated peak dropout
        composition_counts = self.config.get('formulas', {}).get('composition_counts', {})
        total_train = self.config.get('statistics', {}).get('train_spectra', 1)
        self.edge_compositions = set()
        if self.edge_composition_threshold > 0 and composition_counts:
            threshold_count = total_train * self.edge_composition_threshold / 100
            for comp, cnt in composition_counts.items():
                if cnt < threshold_count:
                    self.edge_compositions.add(comp)

        # Probe fingerprint / molecular encoding cache for dimension and output_type
        self.fp_dim, self.fp_output_type = self._probe_cache_config()

        # Build adduct index mapping (from spectra table)
        self.adduct_list = self.config['adducts']['from_spectra_table']
        self.adduct_to_index = {ADDUCT_SYNONYMS.get(a, a): i for i, a in enumerate(self.adduct_list)}
        # 'Unknown' is reserved at index 0 for adducts not in the known list
        self.unknown_adduct_index = self.adduct_to_index.get('Unknown', 0)
        self.default_adduct_index = self.unknown_adduct_index

        # Fragment tree adduct mapping (for adduct_targets)
        self.ft_adduct_list = self.config['adducts']['from_fragment_tree']
        self.ft_adduct_to_index = {a: i for i, a in enumerate(self.ft_adduct_list)}

        # Atom types from config (dynamically determined from dataset)
        self.atom_types = self.config['formulas']['atom_types']
        self.element_map = {element: i for i, element in enumerate(self.atom_types)}
        self.element_masses = np.array(
            self.config['formulas'].get('atom_masses', [0.0] * len(self.atom_types)),
            dtype=np.float32
        )

        # Build spectrum index
        self._build_spectrum_index()

        # Probe field coverage to catch silent data loss early
        self._probe_field_coverage(n_samples=100)
        # Probe fingerprint cache readability to catch environment issues early
        # (e.g. numpy version mismatch causing pickle load failures)
        self._probe_fingerprint_cache()

        # Adduct transform is for evaluation only — prevent accidental training use
        if self.enable_adduct_transform and self.split == 'train':
            raise ValueError(
                "enable_adduct_transform=True is for evaluation only; "
                "do not use during training. The transform rewrites adduct "
                "labels, which would corrupt training supervision."
            )

    def _probe_field_coverage(self, n_samples: int = 100):
        """Randomly sample spectra and check field coverage for silent data loss.

        This extends the fingerprint cache probe to all fields that could be
        silently missing or zeroed due to bugs in processing logic.

        Checks:
        - fragment_tree: cache load success rate
        - precursor atom_counts: should be non-zero for >95% of samples with FT
        - explained_peak_mask: should have >0 explained peaks for >95% with FT
        - parent_targets: should have >0 entries for >90% with FT
        - adduct_targets: should have >0 entries for >95% with FT
        - fingerprint: should be non-null for >95% of samples
        - mz/intensity: all valid peaks should have mz>0 and finite intensity
        """
        import random
        sample_size = min(n_samples, len(self.spectrum_ids))
        if sample_size == 0:
            return

        sampled_indices = random.sample(range(len(self.spectrum_ids)), sample_size)

        checks = {
            'has_fragment_tree': 0,
            'has_precursor_formula': 0,
            'has_explained_peaks': 0,
            'has_parent_relations': 0,
            'has_adduct_targets': 0,
            'has_fingerprint': 0,
            'valid_mz': 0,
            'valid_intensity': 0,
        }
        errors = []

        for idx in sampled_indices:
            try:
                item = self[idx]
            except Exception as e:
                errors.append((idx, str(e)))
                continue

            # Fragment tree
            if item.get('has_fragment_tree'):
                checks['has_fragment_tree'] += 1

                # Precursor formula (atom_counts at precursor position)
                ac = item.get('atom_counts')
                pm = item.get('precursor_mask')
                if ac is not None and pm is not None:
                    pidx = (pm != 0).nonzero(as_tuple=True)[0]
                    if len(pidx) > 0 and (ac[pidx[0]] != 0).any().item():
                        checks['has_precursor_formula'] += 1

                # Explained peaks
                epm = item.get('explained_peak_mask')
                if epm is not None and (epm != 0).any().item():
                    checks['has_explained_peaks'] += 1

                # Parent targets
                pt = item.get('parent_targets')
                if pt is not None and (pt != 0).any().item():
                    checks['has_parent_relations'] += 1

                # Adduct targets
                at = item.get('adduct_targets')
                if at is not None and (at != 0).any().item():
                    checks['has_adduct_targets'] += 1

            # Fingerprint
            if item.get('has_fingerprint'):
                checks['has_fingerprint'] += 1

            # Valid mz (all non-padding peaks should have mz > 0)
            mz = item.get('mz')
            if mz is not None:
                valid = (mz != 0)
                if not valid.any() or (mz[valid] > 0).all().item():
                    checks['valid_mz'] += 1

            # Valid intensity (all non-padding should be finite)
            intensity = item.get('intensity')
            if intensity is not None:
                valid = (mz != 0) if mz is not None else torch.ones_like(intensity, dtype=torch.bool)
                if not valid.any() or torch.isfinite(intensity[valid]).all().item():
                    checks['valid_intensity'] += 1

        n = sample_size - len(errors)
        if n == 0:
            print(f"[WARN] Field coverage probe: all {sample_size} sampled items failed to load.")
            return

        warnings = []
        # Thresholds based on expected coverage from healthy data
        thresholds = {
            'has_fragment_tree': 0.95,
            'has_precursor_formula': 0.95,  # Among those with FT
            'has_explained_peaks': 0.95,    # Among those with FT
            'has_parent_relations': 0.85,   # Some trees have no parent edges
            'has_adduct_targets': 0.90,     # Among those with FT
            'has_fingerprint': 0.50,        # Varies by dataset
            'valid_mz': 0.99,
            'valid_intensity': 0.99,
        }

        ft_count = checks['has_fragment_tree']
        for key, count in checks.items():
            if key in ('has_precursor_formula', 'has_explained_peaks', 'has_parent_relations', 'has_adduct_targets'):
                denom = ft_count if ft_count > 0 else 1
            else:
                denom = n
            rate = count / denom
            threshold = thresholds.get(key, 0.95)
            if rate < threshold:
                warnings.append(f"  {key}: {count}/{denom} ({rate*100:.1f}%) < expected {threshold*100:.0f}%")

        if warnings:
            print(f"[WARN] Field coverage probe ({n}/{sample_size} samples ok):")
            for w in warnings:
                print(w)
            if errors:
                print(f"  {len(errors)} samples threw errors during loading.")
        else:
            print(f"[INFO] Field coverage probe passed ({n}/{sample_size} samples ok).")

    def _probe_cache_config(self) -> Tuple[int, str]:
        """Probe fingerprint/molecular encoding cache directory for metadata.

        Returns:
            Tuple of (dimension, output_type).  If no cache or no config,
            falls back to config['fingerprints']['dimension'] and 'count'.
        """
        if not self.fingerprint_cache_dir or not self.fingerprint_cache_dir.exists():
            fp_dim = self.config.get('fingerprints', {}).get('dimension', 7075)
            return fp_dim, 'count'

        # Priority 1: molecular_encoding_config.json (from generate_molecular_encodings.py)
        me_config_path = self.fingerprint_cache_dir / 'molecular_encoding_config.json'
        if me_config_path.exists():
            try:
                with open(me_config_path, 'r', encoding='utf-8') as f:
                    me_cfg = json.load(f)
                dim = me_cfg.get('dimension', 512)
                out_type = me_cfg.get('output_type', 'continuous')
                return dim, out_type
            except Exception:
                pass

        # Priority 2: fingerprint_config.json (from generate_triple_fingerprints.py)
        fp_config_path = self.fingerprint_cache_dir / 'fingerprint_config.json'
        if fp_config_path.exists():
            try:
                with open(fp_config_path, 'r', encoding='utf-8') as f:
                    fp_cfg = json.load(f)
                dim = fp_cfg.get('total_dim', fp_cfg.get('dimension', 7075))
                return dim, 'count'
            except Exception:
                pass

        # Fallback
        fp_dim = self.config.get('fingerprints', {}).get('dimension', 7075)
        return fp_dim, 'count'

    def _probe_fingerprint_cache(self):
        """Randomly sample a few molecule IDs and test fingerprint cache readability."""
        if not self.fingerprint_cache_dir or not self.fingerprint_cache_dir.exists():
            return

        # Collect unique molecule IDs from spectrum index (limited sample)
        import random
        sample_size = min(10, len(self.spectrum_ids))
        if sample_size == 0:
            return

        # We need molecule_ids, but spectrum_ids only stores spectrum IDs.
        # Fetch a few molecule IDs from the DB directly.
        con = sqlite3.connect(str(self.db_path), uri=True)
        cur = con.cursor()
        # Randomly pick spectrum IDs and get their molecule_ids
        sampled_spec_ids = random.sample(self.spectrum_ids, sample_size)
        placeholders = ','.join('?' * len(sampled_spec_ids))
        cur.execute(f"SELECT DISTINCT molecule_id FROM spectra WHERE id IN ({placeholders})", sampled_spec_ids)
        mol_ids = [row[0] for row in cur.fetchall()]
        con.close()

        if not mol_ids:
            return

        success = 0
        failures = []
        for mol_id in mol_ids:
            fp = self._load_fingerprint(mol_id)
            if fp is not None:
                success += 1
            else:
                failures.append(mol_id)

        if failures:
            fail_rate = len(failures) / len(mol_ids)
            # Only warn if failure rate is high (>30%) or all fail
            if fail_rate >= 0.3:
                print(f"[WARN] Fingerprint cache probe: {len(failures)}/{len(mol_ids)} "
                      f"sampled molecule IDs failed to load ({fail_rate*100:.0f}% failure).")
                print(f"       Cache dir: {self.fingerprint_cache_dir}")
                print(f"       Failed IDs (sample): {failures[:5]}")
                print(f"       Common causes: numpy version mismatch (pickle incompatible "
                      f"between numpy 1.x and 2.x), missing files, or corrupted cache.")

    def _build_spectrum_index(self):
        """Build index of spectrum IDs for this split (lazy loading - no data loaded yet)."""
        con = sqlite3.connect(str(self.db_path), uri=True)
        cur = con.cursor()

        # Query spectra for the split - only fetch IDs and minimal fields needed for validation
        if self.test_molecule_ids is not None:
            # Memory-based split: use the provided set of test molecule IDs
            query = """
                SELECT id, molecule_id, adduct, peaks_json
                FROM spectra
                WHERE ms_level = 2
                  AND peaks_json IS NOT NULL
                  AND peaks_json != ''
                ORDER BY id
            """
            cur.execute(query)

            self.spectrum_ids = []
            self.spectrum_adducts = []
            skipped = 0
            for row in cur.fetchall():
                spec_id, mol_id, adduct, peaks_json = row
                adduct = ADDUCT_SYNONYMS.get(adduct, adduct)

                # Filter by split based on molecule_id
                is_test = mol_id in self.test_molecule_ids
                if self.split == "train" and is_test:
                    continue
                if self.split == "test" and not is_test:
                    continue

                # Validate peaks exist and are parseable
                try:
                    peaks = json.loads(peaks_json)
                    if not peaks:
                        skipped += 1
                        continue
                except (json.JSONDecodeError, TypeError):
                    skipped += 1
                    continue

                self.spectrum_ids.append(spec_id)
                self.spectrum_adducts.append(adduct)
        else:
            # Database-based split: use is_test column
            if self.split == "train":
                query = """
                    SELECT id, molecule_id, adduct, peaks_json
                    FROM spectra
                    WHERE is_test = 0
                      AND ms_level = 2
                      AND peaks_json IS NOT NULL
                      AND peaks_json != ''
                    ORDER BY id
                """
            else:  # test
                query = """
                    SELECT id, molecule_id, adduct, peaks_json
                    FROM spectra
                    WHERE is_test = 1
                      AND ms_level = 2
                      AND peaks_json IS NOT NULL
                      AND peaks_json != ''
                    ORDER BY id
                """
            cur.execute(query)

            self.spectrum_ids = []
            self.spectrum_adducts = []
            skipped = 0
            for row in cur.fetchall():
                spec_id, mol_id, adduct, peaks_json = row
                adduct = ADDUCT_SYNONYMS.get(adduct, adduct)

                # Validate peaks exist and are parseable
                try:
                    peaks = json.loads(peaks_json)
                    if not peaks:
                        skipped += 1
                        continue
                except (json.JSONDecodeError, TypeError):
                    skipped += 1
                    continue

                self.spectrum_ids.append(spec_id)
                self.spectrum_adducts.append(adduct)

        con.close()

        print(f"Dataset index built: {len(self.spectrum_ids)} spectra, {skipped} skipped (no peaks or parse error)")

    def get_adduct_oversample_weights(self) -> np.ndarray:
        """Return per-sample oversampling weights based on adduct form.

        Weights are read from ``config['adducts']['oversample_factors']``.
        If the config section is missing or this is not the train split,
        returns an array of ones (no oversampling).

        Returns:
            Float32 array of shape (len(dataset),).
        """
        if self.split != 'train':
            return np.ones(len(self.spectrum_ids), dtype=np.float32)

        oversample_factors = self.config.get('adducts', {}).get('oversample_factors')
        if not oversample_factors:
            return np.ones(len(self.spectrum_ids), dtype=np.float32)

        weights = np.empty(len(self.spectrum_ids), dtype=np.float32)
        unknown_factor = oversample_factors.get('Unknown', 1.0)
        for i, adduct in enumerate(self.spectrum_adducts):
            weights[i] = oversample_factors.get(adduct, unknown_factor)
        return weights

    def _get_spectrum_source(self, spectrum_id: int) -> tuple:
        """Get source and original_id for a spectrum."""
        con = sqlite3.connect(
            f"file:{self.db_path}?mode=ro",
            uri=True,
            check_same_thread=False
        )
        cur = con.cursor()
        cur.execute("SELECT source, original_id FROM spectra WHERE id = ?", (spectrum_id,))
        row = cur.fetchone()
        con.close()
        if row:
            return row[0], row[1]
        return None, None

    def _sanitize_id(self, original_id: str) -> str:
        """Sanitize original_id for file naming."""
        return re.sub(r"[^A-Za-z0-9\-.]", "_", str(original_id))

    def _load_fragment_tree_from_cache(self, spectrum: Dict) -> Optional[Dict]:
        """Load fragment tree from cache directory."""
        if not self.fragment_cache_dir or not self.fragment_cache_dir.exists():
            return None

        source, original_id = self._get_spectrum_source(spectrum['spectrum_id'])
        if not source or not original_id:
            return None

        safe_id = self._sanitize_id(original_id)
        json_path = self.fragment_cache_dir / f"{source}__{safe_id}.json"

        if not json_path.exists():
            return None

        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return None

    def _load_fragment_tree_from_db(self, spectrum: Dict) -> Optional[Dict]:
        """Load fragment tree from database fragment_tree_json column."""
        if not spectrum['has_fragment_tree_db']:
            return None

        con = sqlite3.connect(
            f"file:{self.db_path}?mode=ro",
            uri=True,
            check_same_thread=False
        )
        cur = con.cursor()
        cur.execute(
            "SELECT fragment_tree_json FROM spectra WHERE id = ?",
            (spectrum['spectrum_id'],)
        )
        row = cur.fetchone()
        con.close()

        if not row or not row[0]:
            return None

        try:
            return json.loads(row[0])
        except Exception:
            return None

    def _load_fragment_tree(self, spectrum: Dict) -> Optional[Dict]:
        """Load fragment tree from cache or database."""
        if self.use_fragment_cache:
            ft = self._load_fragment_tree_from_cache(spectrum)
            if ft:
                return ft

        return self._load_fragment_tree_from_db(spectrum)

    def _flatten_fragments(self, node: Dict, parent_flat_idx: int = None, result: List[Dict] = None) -> List[Dict]:
        """Recursively flatten a nested fragment tree into a list."""
        if result is None:
            result = []
        node_copy = dict(node)
        node_copy['parent_flat_idx'] = parent_flat_idx
        # Remove children from copy to avoid deep nesting in flat list
        node_copy.pop('children', None)
        result.append(node_copy)
        current_idx = len(result) - 1
        for child in node.get('children', []):
            self._flatten_fragments(child, parent_flat_idx=current_idx, result=result)
        return result

    def _extract_peak_idx_from_fragment(self, frag: Dict, peaks: List[tuple], mz_tolerance: float = 0.02) -> Optional[int]:
        """Find the spectrum peak index corresponding to a fragment.

        MAGMa fragment tree JSON contains 'mz' field that exactly matches
        the spectrum peak m/z. The 'id' suffix (e.g., '15360_4') is NOT
        the peak index — it is an internal MAGMa node identifier.
        """
        # Primary: match by frag['mz'] (exact match, 99.1% success rate)
        fmz = frag.get('mz')
        if fmz is not None and peaks:
            best_idx = None
            best_diff = float('inf')
            for i, (pmz, _) in enumerate(peaks):
                diff = abs(fmz - pmz)
                if diff < best_diff:
                    best_diff = diff
                    best_idx = i
            if best_diff < mz_tolerance:
                return best_idx
            # If primary mz match fails, do NOT fall back to id suffix.
            # The id suffix is an internal MAGMa node identifier, not a peak
            # index. Using it as a fallback causes false matches (e.g., a
            # fragment with id suffix '19' gets mapped to peak 19 even when
            # its mz is 70 Da away), which overwrites the root fragment
            # (precursor) mapping and leaves the precursor atom_counts empty.
            return None

        return None

    def _parse_formula_to_counts(self, formula: str) -> np.ndarray:
        """
        Parse molecular formula to atom counts.

        Args:
            formula: Molecular formula string (e.g., "C6H12O6", "C7H5ClO2")

        Returns:
            Array of shape (num_atom_types,) with counts for each element
            in the order defined by config['formulas']['atom_types'].
        """
        counts = np.zeros(len(self.atom_types), dtype=np.float32)
        if not formula:
            return counts

        # Pattern to match any element: capital letter + optional lowercase
        pattern = r'([A-Z][a-z]*)(\d*)'
        matches = re.findall(pattern, formula)

        for element, count_str in matches:
            if element in self.element_map:
                count = int(count_str) if count_str else 1
                counts[self.element_map[element]] = count

        return counts

    @staticmethod
    def _parse_dropout_segments(segments_str):
        """Parse "20:0.4,50:0.1" -> [(20,0.4), (50,0.1)]."""
        if not segments_str:
            return None
        segments = []
        for part in segments_str.split(','):
            th, prob = part.split(':')
            segments.append((int(th), float(prob)))
        segments.sort(key=lambda x: x[0])
        return segments

    def _get_peak_dropout_prob(self, n_peaks):
        """Return peak-dropout probability for a spectrum with n_peaks real peaks."""
        # Adaptive segments take priority
        if self._peak_dropout_segments:
            for th, prob in self._peak_dropout_segments:
                if n_peaks <= th:
                    return prob
            return 0.0  # beyond all thresholds -> no dropout
        # Fallback to uniform
        return self.peak_dropout_prob

    def _create_precursor_mask(
        self,
        peaks: List,
        precursor_mz: float,
        mz_tolerance: float = 0.02
    ) -> np.ndarray:
        """
        Create mask for precursor ion peak.
        Selects the STRONGEST peak within tolerance as the precursor.
        The precursor is guaranteed to be in the peaks list (virtual peak added if needed).
        """
        N = len(peaks)
        mask = np.zeros(N, dtype=np.float32)

        if precursor_mz > 0:
            # Select the strongest peak within tolerance as precursor
            best_idx = None
            best_intensity = -1.0
            for i, (mz, intensity) in enumerate(peaks):
                if abs(mz - precursor_mz) < mz_tolerance:
                    if intensity > best_intensity:
                        best_intensity = intensity
                        best_idx = i
            if best_idx is not None:
                mask[best_idx] = 1.0
                return mask

        return mask

    def _load_molecular_encoding(self, molecule_id: int) -> Optional[np.ndarray]:
        """Load precomputed molecular encoding from pickle file.

        Supports both:
        - Single directory: {cache_dir}/{molecule_id}.pkl
        - Split subdirectories: {cache_dir}/{subdir}/{molecule_id}.pkl
          where subdir is computed as (mol_id - 1) // split_size + 1, zero-padded to 4 digits
        """
        if not self.fingerprint_cache_dir or not self.fingerprint_cache_dir.exists():
            return None

        pkl_path = self.fingerprint_cache_dir / f"{molecule_id}.pkl"
        if pkl_path.exists():
            try:
                with open(pkl_path, 'rb') as f:
                    return pickle.load(f)
            except Exception as e:
                # Log the first few pickle errors to help diagnose environment issues
                if not hasattr(self, '_fp_load_errors_logged'):
                    self._fp_load_errors_logged = 0
                if self._fp_load_errors_logged < 3:
                    print(f"[WARN] Failed to load molecular encoding {pkl_path}: {e}")
                    self._fp_load_errors_logged += 1
                pass

        # Try subdirectory pattern (split storage)
        # Pattern: 0001/, 0002/, etc. with split_size=10000
        # mol_id=1 -> 0001/1.pkl, mol_id=15000 -> 0002/15000.pkl
        split_size = 10000  # Default, matches generate_triple_fingerprints.py
        subdir_num = (molecule_id - 1) // split_size + 1
        subdir_name = f"{subdir_num:04d}"
        subdir_path = self.fingerprint_cache_dir / subdir_name

        if subdir_path.exists():
            pkl_path = subdir_path / f"{molecule_id}.pkl"
            if pkl_path.exists():
                try:
                    with open(pkl_path, 'rb') as f:
                        return pickle.load(f)
                except Exception as e:
                    if not hasattr(self, '_fp_load_errors_logged'):
                        self._fp_load_errors_logged = 0
                    if self._fp_load_errors_logged < 3:
                        print(f"[WARN] Failed to load molecular encoding {pkl_path}: {e}")
                        self._fp_load_errors_logged += 1
                    pass

        return None

    # Backward-compatible alias
    _load_fingerprint = _load_molecular_encoding

    def __len__(self) -> int:
        return len(self.spectrum_ids)

    def _query_spectrum_data(self, spectrum_id: int) -> Dict:
        """Query spectrum data from database on-demand."""
        # Use URI with mode=ro for thread-safe read access
        con = sqlite3.connect(
            f"file:{self.db_path}?mode=ro",
            uri=True,
            check_same_thread=False
        )
        cur = con.cursor()
        cur.execute("""
            SELECT id, molecule_id, adduct, peaks_json,
                   collision_energy, is_nce, ion_mode, ms_level, precursor_mz,
                   formula, fragment_tree_json, instrument_type
            FROM spectra WHERE id = ?
        """, (spectrum_id,))
        row = cur.fetchone()
        con.close()

        if not row:
            raise ValueError(f"Spectrum {spectrum_id} not found in database")

        (spec_id, mol_id, adduct, peaks_json,
         collision_energy, is_nce, ion_mode, ms_level, precursor_mz,
         formula, fragment_tree_json, instrument_type_raw) = row
        adduct = ADDUCT_SYNONYMS.get(adduct, adduct)

        # Parse peaks
        peaks = json.loads(peaks_json)

        # Parse adduct
        adduct_idx = self.adduct_to_index.get(adduct, self.default_adduct_index)

        # Parse ion mode (0=negative, 1=positive)
        if ion_mode is not None and str(ion_mode).lower() in ('positive', 'pos', '+', '1'):
            ion_mode_idx = 1
        else:
            ion_mode_idx = 0

        # Check fragment tree availability
        has_ft_in_db = fragment_tree_json is not None and fragment_tree_json.strip() != ''

        # Check if adduct is known (mapped to a non-Unknown index)
        has_adduct_known = (adduct_idx != self.unknown_adduct_index)

        # Classify instrument type: lowercase → orbitrap / qtof / other
        if instrument_type_raw:
            inst_lower = str(instrument_type_raw).lower()
            if 'orbitrap' in inst_lower:
                instrument_type = 'orbitrap'
            elif 'qtof' in inst_lower or 'q-tof' in inst_lower:
                instrument_type = 'qtof'
            else:
                instrument_type = 'other'
        else:
            instrument_type = 'other'

        return {
            'spectrum_id': spec_id,
            'molecule_id': mol_id,
            'adduct': adduct if adduct else '',
            'adduct_index': adduct_idx,
            'has_adduct_known': has_adduct_known,
            'peaks': peaks,
            # Use -1.0 as sentinel for missing CE; PeaksEncoder detects negative
            # values and replaces them with the learnable unknown_ce_embed.
            # Previously missing CE was mapped to 0.0, which is a real collision
            # energy value, causing the model to never see the unknown CE path.
            'collision_energy': float(collision_energy) if collision_energy is not None else -1.0,
            'is_nce': int(is_nce) if is_nce is not None else 0,
            'ion_mode': ion_mode_idx,
            'ms_level': ms_level,
            'precursor_mz': float(precursor_mz) if precursor_mz else 0.0,
            'formula': formula if formula else '',
            'has_fragment_tree_db': has_ft_in_db,
            'instrument_type': instrument_type,
        }

    def _apply_adduct_transform(self, spectrum: Dict) -> bool:
        """Map an untrained adduct form to a trained one by transforming precursor m/z.

        Modifies ``spectrum`` in-place:
        - ``precursor_mz`` → transformed value
        - ``peaks`` precursor peak m/z → transformed value
        - ``adduct``, ``adduct_index``, ``has_adduct_known`` → target adduct

        Returns:
            True if a transform was applied, False otherwise.
        """
        adduct = spectrum.get('adduct', '')
        transform = ADDUCT_TRANSFORM.get(adduct)
        if transform is None:
            return False

        old_precursor_mz = spectrum['precursor_mz']
        if old_precursor_mz <= 0:
            return False  # no meaningful transform with missing/zero precursor

        factor = transform['factor']
        offset = transform['offset']
        new_precursor_mz = factor * old_precursor_mz + offset

        # Transform precursor peak m/z in the raw peaks list so that the
        # measured m/z stays consistent with the new precursor_mz.
        # Tolerance matches __getitem__ precursor search (0.02 Da) to avoid
        # double-precursor edge cases where transform finds a peak but the
        # subsequent __getitem__ search does not.
        peaks = spectrum['peaks']
        best_idx = None
        best_diff = float('inf')
        for i, (mz, _intensity) in enumerate(peaks):
            diff = abs(mz - old_precursor_mz)
            if diff < best_diff:
                best_diff = diff
                best_idx = i

        if best_idx is not None and best_diff < 0.02:
            old_mz, intensity = peaks[best_idx]
            new_mz = factor * old_mz + offset
            peaks[best_idx] = [new_mz, intensity]  # list (not tuple) for type consistency

        # Replace adduct metadata. Stash the original form first so that
        # per-adduct evaluation metrics can still be sliced by the adduct
        # as it appears in the database (before this transform).
        spectrum['original_adduct'] = ADDUCT_SYNONYMS.get(adduct, adduct)
        spectrum['precursor_mz'] = new_precursor_mz
        target_adduct = transform['target_adduct']
        spectrum['adduct'] = target_adduct
        spectrum['adduct_index'] = self.adduct_to_index.get(
            target_adduct, self.default_adduct_index
        )
        spectrum['has_adduct_known'] = (
            spectrum['adduct_index'] != self.unknown_adduct_index
        )

        # Stash transform params so downstream code can fix fragment tree root m/z
        spectrum['_adduct_transform_applied'] = True
        spectrum['_adduct_transform_factor'] = factor
        spectrum['_adduct_transform_offset'] = offset

        return True

    @staticmethod
    def _fix_root_fragment_mz(ft_data: Dict, factor: float, offset: float) -> None:
        """Transform the fragment-tree root node m/z to match the adduct-transformed precursor.

        Assumes ``root_fragments[0]`` is the root fragment (standard MAGMa format).
        Its ``mz`` is updated with the same ``factor``/``offset`` applied to
        precursor_mz, and ``ion`` is cleared so that the downstream theory_mz
        computation uses the transformed m/z directly instead of
        ``frag_mass + old_ion_correction``.
        """
        tree = ft_data.get("tree") or {}
        root_fragments = tree.get("fragments", [])
        if not root_fragments:
            return

        root = root_fragments[0]
        old_mz = root.get('mz', 0.0)
        if old_mz > 0:
            root['mz'] = factor * old_mz + offset

        # Clear ion so theory_mz = frag['mz'] (transformed) instead of
        # frag_mass + ion_correction (which would use the old, wrong ion).
        root['ion'] = ''

    def __getitem__(self, idx: int) -> Dict:
        """
        Get a single spectrum sample (lazy loading - data queried on demand).
        """
        spectrum_id = self.spectrum_ids[idx]
        spectrum = self._query_spectrum_data(spectrum_id)

        # Compute element composition key for differentiated dropout
        formula = spectrum.get('formula', '')
        if formula and self.edge_peak_dropout_multiplier != 1.0:
            comp_key = ''.join(sorted(set(re.findall(r'[A-Z][a-z]*', formula))))
            is_edge = comp_key in self.edge_compositions
        else:
            is_edge = False
            comp_key = ''

        # ── Adduct transform (evaluation-time preprocessing) ──
        # Maps untrained adduct forms (e.g. [M+2H]2+) to trained ones
        # (e.g. [M+H]+) by applying a linear transform to precursor_mz.
        was_adduct_transformed = False
        if self.enable_adduct_transform:
            was_adduct_transformed = self._apply_adduct_transform(spectrum)

        # Parse peaks
        peaks = list(spectrum['peaks'])
        precursor_mz = spectrum['precursor_mz']

        # Load fragment tree BEFORE peak filtering (fragment tree peak_idx refers to original order)
        ft_data = self._load_fragment_tree(spectrum)
        has_fragment_tree = ft_data is not None

        # Fix fragment tree root node m/z to match the transformed precursor
        if was_adduct_transformed and ft_data is not None:
            self._fix_root_fragment_mz(
                ft_data,
                spectrum['_adduct_transform_factor'],
                spectrum['_adduct_transform_offset'],
            )

        # Find precursor in peak list: select the STRONGEST peak within tolerance
        precursor_idx = None
        precursor_intensity = -1.0
        if precursor_mz > 0:
            for i, (mz_val, intensity) in enumerate(peaks):
                if abs(mz_val - precursor_mz) < 0.02:  # tolerance
                    if intensity > precursor_intensity:
                        precursor_intensity = intensity
                        precursor_idx = i

        # If precursor not found, add virtual precursor with intensity=0
        if precursor_idx is None and precursor_mz > 0:
            peaks.append((precursor_mz, 0.0))
            precursor_idx = len(peaks) - 1

        # Truncate by intensity: keep top (max_peaks-1) non-precursor peaks + precursor
        # This preserves the most informative peaks instead of low-m/z noise
        if len(peaks) > self.max_peaks:
            if precursor_idx is not None:
                other_peaks = [(i, p) for i, p in enumerate(peaks) if i != precursor_idx]
                other_peaks_sorted = sorted(other_peaks, key=lambda x: x[1][1], reverse=True)
                selected_other = other_peaks_sorted[:self.max_peaks - 1]
                selected_indices = {i for i, _ in selected_other}
                selected_indices.add(precursor_idx)
            else:
                peaks_sorted = sorted(enumerate(peaks), key=lambda x: x[1][1], reverse=True)
                selected_indices = {i for i, _ in peaks_sorted[:self.max_peaks]}

            # Preserve original order for fragment tree remapping consistency
            peaks = [peaks[i] for i in range(len(peaks)) if i in selected_indices]

            # Update precursor_idx in the filtered list.
            # Select the STRONGEST peak within tolerance (consistent with the
            # initial search above and _create_precursor_mask below), NOT the
            # first match — breaks when multiple peaks fall within tolerance
            # and the strongest one is not first in original order.
            if precursor_idx is not None:
                best_i = None
                best_intensity = -1.0
                for i, (mz_val, intensity) in enumerate(peaks):
                    if abs(mz_val - precursor_mz) < 0.02:
                        if intensity > best_intensity:
                            best_intensity = intensity
                            best_i = i
                if best_i is not None:
                    precursor_idx = best_i

        # Save original order for fragment tree remapping
        original_peaks = list(peaks)

        # Sort peaks by m/z ascending (required for correct delta embedding)
        peaks = sorted(peaks, key=lambda p: p[0])

        # Build mapping from original peak index to new sorted index
        sorted_indices = sorted(range(len(original_peaks)), key=lambda i: original_peaks[i][0])
        old_to_new = {old_idx: new_idx for new_idx, old_idx in enumerate(sorted_indices)}

        N = len(peaks)  # Guaranteed <= self.max_peaks after filtering

        # Extract mz and intensity
        mz_values = np.zeros(self.max_peaks, dtype=np.float32)
        intensity_values = np.zeros(self.max_peaks, dtype=np.float32)

        for i in range(N):
            mz_values[i] = peaks[i][0]
            intensity_values[i] = peaks[i][1]

        # Create precursor mask BEFORE augmentations so peak dropout can protect it
        precursor_mask = self._create_precursor_mask(peaks, precursor_mz)

        # Intensity augmentation (training only, applied BEFORE base-peak normalization)
        if self.split == 'train' and self.intensity_noise_ratio > 0:
            noise = np.random.uniform(-self.intensity_noise_ratio, self.intensity_noise_ratio, size=N)
            intensity_values[:N] *= (1.0 + noise)
            intensity_values[:N] = np.maximum(intensity_values[:N], 0.0)

        # Peak dropout (training only, intensity-weighted, before normalization)
        dropped_indices = []
        dropout_prob = self._get_peak_dropout_prob(N)
        if self.split == 'train' and dropout_prob > 0 and N > 0:
            max_int = intensity_values[:N].max()
            if max_int > 0:
                for pi in range(N):
                    if precursor_mask[pi] == 1:
                        continue  # never drop the precursor peak
                    int_rel = intensity_values[pi] / max_int
                    edge_mult = self.edge_peak_dropout_multiplier if is_edge else 1.0
                    drop_p = dropout_prob * edge_mult * (1.0 - int_rel)
                    if np.random.random() < drop_p:
                        intensity_values[pi] = 0.0
                        dropped_indices.append(pi)

        # Apply intensity normalization (only on valid peaks, not padding)
        if N > 0 and self.intensity_normalization != 'none':
            if self.intensity_normalization == 'base_peak':
                max_intensity = intensity_values[:N].max()
                if max_intensity > 0:
                    intensity_values[:N] /= max_intensity
            elif self.intensity_normalization == 'tic':
                tic = intensity_values[:N].sum()
                if tic > 0:
                    intensity_values[:N] /= tic

        # Pad/truncate precursor mask to max_peaks
        if len(precursor_mask) < self.max_peaks:
            precursor_mask = np.pad(precursor_mask, (0, self.max_peaks - len(precursor_mask)))
        precursor_mask = precursor_mask[:self.max_peaks]

        # Load molecular encoding (fingerprint or continuous vector)
        fingerprint = self._load_molecular_encoding(spectrum['molecule_id'])
        has_fingerprint = fingerprint is not None
        if fingerprint is not None:
            fingerprint = torch.from_numpy(fingerprint.astype(np.float32))

        # Load fragment tree targets with index remapping
        atom_counts = None
        adduct_targets = None
        parent_targets = None
        explained_peak_mask = None  # 1 = peak has fragment tree annotation, 0 = unexplained
        theoretical_mz = None  # theoretical m/z from annotated formula+ion (more accurate than measured)
        has_full_fragment_tree = False

        if ft_data is not None:
            tree = ft_data.get("tree") or {}  # Fix: handle tree=None
            root_fragments = tree.get("fragments", [])

            if root_fragments:
                has_full_fragment_tree = True
                # Flatten nested tree structure (children are nested under each node)
                fragments = self._flatten_fragments(root_fragments[0])
                num_atom_types = len(self.atom_types)
                num_ft_adducts = len(self.ft_adduct_list)

                # Initialize targets
                atom_counts = np.zeros((self.max_peaks, num_atom_types), dtype=np.float32)
                adduct_targets = np.zeros((self.max_peaks, num_ft_adducts), dtype=np.float32)
                parent_targets = np.zeros((self.max_peaks, self.max_peaks), dtype=np.float32)
                explained_peak_mask = np.zeros(self.max_peaks, dtype=np.float32)
                theoretical_mz = np.zeros(self.max_peaks, dtype=np.float32)

                # Build fragment index by ORIGINAL peak_idx (extracted from id suffix or mz match)
                frag_by_peak_original = {}
                for i, frag in enumerate(fragments):
                    # Special case: root fragment (precursor) maps to the known precursor position.
                    # This avoids mismatch between _extract_peak_idx_from_fragment (nearest mz)
                    # and _create_precursor_mask (strongest peak) when multiple peaks are within
                    # tolerance of precursor_mz.
                    if frag.get('bond_breaks', 0) == 0 and not frag.get('loss'):
                        # precursor_idx was recomputed after truncation in original_peaks order
                        if precursor_idx is not None and 0 <= precursor_idx < len(original_peaks):
                            old_peak_idx = precursor_idx
                        else:
                            old_peak_idx = self._extract_peak_idx_from_fragment(frag, original_peaks)
                    else:
                        old_peak_idx = self._extract_peak_idx_from_fragment(frag, original_peaks)
                    if old_peak_idx is not None and 0 <= old_peak_idx < len(original_peaks):
                        frag_by_peak_original[old_peak_idx] = i

                # Fill atom counts and adduct targets with REMAPPED indices
                # Validate each annotation: skip if theoretical m/z deviates from measured
                MZ_TOLERANCE = 0.05  # Da; skip peaks with clearly wrong annotations
                for old_peak_idx, frag_idx in frag_by_peak_original.items():
                    new_peak_idx = old_to_new.get(old_peak_idx)
                    if new_peak_idx is None or new_peak_idx >= self.max_peaks:
                        continue

                    frag = fragments[frag_idx]

                    # Compute theoretical m/z for validation
                    frag_mass = frag.get('mass', 0.0)
                    ion = frag.get('ion', '')
                    normalized_ion = normalize_adduct_ion(ion)
                    ion_corr = ion_mass_correction(normalized_ion)

                    # When ion is empty, use frag['mz'] directly as theory_mz.
                    # This fixes root fragments (precursor) where mass is neutral mass
                    # but mz is [M+ion]+; ion correction is missing in MAGMa output.
                    if not ion or ion == '':
                        theory_mz = frag.get('mz', 0.0)
                    else:
                        theory_mz = frag_mass + ion_corr if frag_mass and frag_mass > 0 else 0.0

                    # Validate against measured peak m/z
                    measured_mz = peaks[new_peak_idx][0] if new_peak_idx < len(peaks) else 0.0
                    if theory_mz > 0 and abs(theory_mz - measured_mz) > MZ_TOLERANCE:
                        # Bad annotation: skip this peak entirely (don't mark as explained)
                        continue

                    # Annotation is reliable — set all targets
                    explained_peak_mask[new_peak_idx] = 1.0
                    theoretical_mz[new_peak_idx] = theory_mz

                    # Atom counts
                    formula = frag.get('formula', '')
                    atom_counts[new_peak_idx] = self._parse_formula_to_counts(formula)

                    # Adduct targets (from fragment tree ions)
                    if normalized_ion and normalized_ion in self.ft_adduct_to_index:
                        adduct_targets[new_peak_idx, self.ft_adduct_to_index[normalized_ion]] = 1.0

                # Fill parent targets with REMAPPED indices
                for i, frag in enumerate(fragments):
                    parent_flat_idx = frag.get('parent_flat_idx')
                    old_peak_idx = self._extract_peak_idx_from_fragment(frag, original_peaks)

                    if parent_flat_idx is not None and old_peak_idx is not None:
                        parent_frag = fragments[parent_flat_idx]
                        old_parent_peak_idx = self._extract_peak_idx_from_fragment(parent_frag, original_peaks)

                        if old_parent_peak_idx is not None:
                            new_parent_peak_idx = old_to_new.get(old_parent_peak_idx)
                            new_peak_idx = old_to_new.get(old_peak_idx)

                            if (new_parent_peak_idx is not None and new_peak_idx is not None and
                                new_parent_peak_idx < self.max_peaks and new_peak_idx < self.max_peaks):
                                # Skip self-parent (can happen when parent/child map to same peak)
                                if new_peak_idx != new_parent_peak_idx:
                                    parent_targets[new_peak_idx, new_parent_peak_idx] = 1.0

        # Determine whether to use DB formula for the precursor position.
        # - No fragment tree: always use DB formula as fallback
        # - Adduct transformed: override FT root formula with authoritative DB formula
        #   (the fragment tree root node may carry adduct-specific artifacts for
        #   multi-charge or dimer forms that were transformed away).
        _needs_db_precursor_formula = (
            (not has_full_fragment_tree) or was_adduct_transformed
        )
        if _needs_db_precursor_formula and spectrum.get('formula'):
            num_atom_types = len(self.atom_types)
            if atom_counts is None:
                atom_counts = np.zeros((self.max_peaks, num_atom_types), dtype=np.float32)
            if explained_peak_mask is None:
                explained_peak_mask = np.zeros(self.max_peaks, dtype=np.float32)

            # Find precursor peak in sorted peaks using precursor_mask
            precursor_idx = None
            if precursor_mz > 0:
                pm = precursor_mask[:len(peaks)]
                if pm.any():
                    precursor_idx = int(np.where(pm)[0][0])

            if precursor_idx is not None and precursor_idx < self.max_peaks:
                formula = spectrum['formula']
                atom_counts[precursor_idx] = self._parse_formula_to_counts(formula)
                explained_peak_mask[precursor_idx] = 1.0
                if theoretical_mz is None:
                    theoretical_mz = np.zeros(self.max_peaks, dtype=np.float32)

                # Compute precursor theoretical m/z with correct ion correction
                # from spectrum['adduct'] (spectra table), NOT fragment tree 'ion'.
                # This ensures mass consistency loss compares predicted and target
                # ion m/z using the same correction for both.
                from .adduct_normalizer import spectra_adduct_mass_correction, is_spectra_adduct_known
                neutral_mass = atom_counts[precursor_idx] @ self.element_masses
                adduct_str = spectrum.get('adduct', '')
                adduct_str = ADDUCT_SYNONYMS.get(adduct_str, adduct_str)
                if is_spectra_adduct_known(adduct_str):
                    ion_corr = spectra_adduct_mass_correction(adduct_str)
                    theoretical_mz[precursor_idx] = neutral_mass + ion_corr
                else:
                    # Unknown adduct: use measured precursor_mz from DB as fallback
                    theoretical_mz[precursor_idx] = spectrum.get('precursor_mz', 0.0)

        # m/z jitter (training only, applied AFTER fragment tree mapping/validation)
        # This ensures fragment tree index remapping and mz validation use original values.
        if self.split == 'train' and self.mz_jitter_ppm > 0:
            jitter = np.random.uniform(-self.mz_jitter_ppm, self.mz_jitter_ppm, size=N) * 1e-6
            mz_values[:N] *= (1.0 + jitter)
            mz_values[:N] = np.maximum(mz_values[:N], 0.0)

        # Convert to tensors
        if atom_counts is not None:
            atom_counts = torch.from_numpy(atom_counts)
        if adduct_targets is not None:
            adduct_targets = torch.from_numpy(adduct_targets)
        if parent_targets is not None:
            parent_targets = torch.from_numpy(parent_targets)
        if explained_peak_mask is not None:
            explained_peak_mask = torch.from_numpy(explained_peak_mask)
        if theoretical_mz is not None:
            theoretical_mz = torch.from_numpy(theoretical_mz)

        return {
            # Input features
            'mz': torch.from_numpy(mz_values),
            'intensity': torch.from_numpy(intensity_values),
            'collision_energy': spectrum['collision_energy'],
            'is_nce': spectrum['is_nce'],
            'ion_mode': spectrum['ion_mode'],
            'adduct_index': spectrum['adduct_index'],
            'precursor_mask': torch.from_numpy(precursor_mask),

            # Target outputs (None if unavailable)
            'fingerprint': fingerprint,
            'atom_counts': atom_counts,
            'adduct_targets': adduct_targets,
            'parent_targets': parent_targets,

            # Per-peak mask: 1 = peak has fragment tree annotation, 0 = unexplained
            'explained_peak_mask': explained_peak_mask,
            'theoretical_mz': theoretical_mz,

            # Metadata
            'has_fragment_tree': has_fragment_tree,
            'has_fingerprint': has_fingerprint,
            'has_adduct_known': spectrum.get('has_adduct_known', True),
            'spectrum_id': spectrum['spectrum_id'],
            'molecule_id': spectrum['molecule_id'],
            'formula': spectrum.get('formula', ''),
            'num_peaks': N,
            'dropped_peak_indices': dropped_indices if dropped_indices else [],
            # Mass-correction fields
            'precursor_mz': float(precursor_mz) if precursor_mz else 0.0,
            'adduct': ADDUCT_SYNONYMS.get(spectrum.get('adduct', ''), spectrum.get('adduct', '')),
            # Adduct as it appears in the DB before any adduct transform;
            # equals 'adduct' when no transform was applied. Used by metrics
            # for per-adduct slicing so transformed samples keep their
            # original adduct bucket.
            'original_adduct': spectrum.get('original_adduct') or ADDUCT_SYNONYMS.get(
                spectrum.get('adduct', ''), spectrum.get('adduct', '')),
            'instrument_type': spectrum.get('instrument_type', 'other'),
        }

    def get_collate_fn(self):
        """Return a collate function bound to this dataset's configuration.

        This ensures correct tensor dimensions even when batch items lack
        certain fields (e.g., no fragment tree data in a batch).
        """
        config = self.config
        fp_dim = getattr(self, 'fp_dim', config['fingerprints']['dimension'])
        num_atom_types = len(config['formulas']['atom_types'])
        adduct_targets_dim = len(config['adducts']['from_fragment_tree'])
        # Fixed padding length (dataset max_peaks) instead of per-batch maximum:
        # keeps the padding layout constant across batches so that evaluation
        # results are independent of batch composition and reproduce the
        # published numbers obtained with fixed max_peaks padding.
        fixed_max_peaks = self.max_peaks

        def _collate_fn(batch: List[Dict]) -> Dict:
            max_peaks = fixed_max_peaks
            batch_size = len(batch)

            mz = torch.zeros(batch_size, max_peaks)
            intensity = torch.zeros(batch_size, max_peaks)
            collision_energy = torch.zeros(batch_size)
            is_nce = torch.zeros(batch_size)
            ion_mode = torch.zeros(batch_size, dtype=torch.long)
            adduct_index = torch.zeros(batch_size, dtype=torch.long)
            adduct_known_mask = torch.ones(batch_size, dtype=torch.bool)
            precursor_mz_tensor = torch.zeros(batch_size)
            adduct_strs = [''] * batch_size
            original_adduct_strs = [''] * batch_size
            precursor_mask = torch.zeros(batch_size, max_peaks)
            peak_mask = torch.zeros(batch_size, max_peaks, dtype=torch.bool)

            fingerprint = torch.zeros(batch_size, fp_dim)
            has_fingerprint = torch.zeros(batch_size, dtype=torch.bool)
            has_fragment_tree = torch.zeros(batch_size, dtype=torch.bool)

            atom_counts = torch.zeros(batch_size, max_peaks, num_atom_types)
            adduct_targets = torch.zeros(batch_size, max_peaks, adduct_targets_dim)
            parent_targets = torch.zeros(batch_size, max_peaks, max_peaks)
            explained_peak_mask = torch.zeros(batch_size, max_peaks)
            theoretical_mz = torch.zeros(batch_size, max_peaks)

            num_peaks = torch.zeros(batch_size, dtype=torch.long)
            spectrum_ids = []
            molecule_ids = []
            instrument_types = ['other'] * batch_size

            for i, item in enumerate(batch):
                N = item['num_peaks']
                num_peaks[i] = N

                mz[i, :N] = item['mz'][:N]
                intensity[i, :N] = item['intensity'][:N]
                collision_energy[i] = item['collision_energy']
                is_nce[i] = item['is_nce']
                ion_mode[i] = item['ion_mode']
                adduct_index[i] = item['adduct_index']
                adduct_known_mask[i] = item.get('has_adduct_known', True)
                precursor_mz_tensor[i] = item.get('precursor_mz', 0.0)
                adduct_strs[i] = item.get('adduct', '')
                adduct_strs[i] = ADDUCT_SYNONYMS.get(adduct_strs[i], adduct_strs[i])
                original_adduct_strs[i] = item.get('original_adduct', '') or adduct_strs[i]
                original_adduct_strs[i] = ADDUCT_SYNONYMS.get(
                    original_adduct_strs[i], original_adduct_strs[i])
                precursor_mask[i, :N] = item['precursor_mask'][:N]
                peak_mask[i, :N] = True

                # Apply peak dropout (dropped peaks invisible to attention)
                for di in item.get('dropped_peak_indices', []):
                    if di < max_peaks:
                        peak_mask[i, di] = False

                spectrum_ids.append(item['spectrum_id'])
                molecule_ids.append(item['molecule_id'])

                instrument_types[i] = item.get('instrument_type', 'other')

                if item['fingerprint'] is not None:
                    fingerprint[i] = item['fingerprint']
                    has_fingerprint[i] = True

                if item['has_fragment_tree']:
                    has_fragment_tree[i] = True

                if item['atom_counts'] is not None:
                    atom_counts[i, :N] = item['atom_counts'][:N]
                if item['explained_peak_mask'] is not None:
                    explained_peak_mask[i, :N] = item['explained_peak_mask'][:N]
                if item['theoretical_mz'] is not None:
                    theoretical_mz[i, :N] = item['theoretical_mz'][:N]

                if item['has_fragment_tree']:
                    if item['adduct_targets'] is not None and item['adduct_targets'].shape[-1] > 0:
                        ad = item['adduct_targets'][:N]
                        if ad.shape[-1] != adduct_targets_dim:
                            if ad.shape[-1] < adduct_targets_dim:
                                ad = torch.nn.functional.pad(ad, (0, adduct_targets_dim - ad.shape[-1]))
                            else:
                                ad = ad[:, :adduct_targets_dim]
                        adduct_targets[i, :N] = ad
                    if item['parent_targets'] is not None:
                        parent_targets[i, :N, :N] = item['parent_targets'][:N, :N]

            return {
                'mz': mz,
                'intensity': intensity,
                'collision_energy': collision_energy,
                'is_nce': is_nce,
                'ion_mode': ion_mode,
                'adduct_index': adduct_index,
                'adduct_known_mask': adduct_known_mask,
                'precursor_mask': precursor_mask,
                'peak_mask': peak_mask,
                'fingerprint': fingerprint,
                'has_fingerprint': has_fingerprint,
                'atom_counts': atom_counts,
                'adduct_targets': adduct_targets,
                'parent_targets': parent_targets,
                'explained_peak_mask': explained_peak_mask,
                'theoretical_mz': theoretical_mz,
                'has_fragment_tree': has_fragment_tree,
                'num_peaks': num_peaks,
                'spectrum_ids': spectrum_ids,
                'molecule_ids': molecule_ids,
                'precursor_mz': precursor_mz_tensor,
                'adduct': adduct_strs,
                'original_adduct': original_adduct_strs,
                'instrument_types': instrument_types,
            }

        return _collate_fn

    def get_spectrum_ids(self) -> List[int]:
        """Return list of spectrum IDs in dataset order."""
        return self.spectrum_ids

    def get_anchor_spectra(self) -> List[Dict]:
        """
        Load training (non-test) anchor spectra from the database.

        Filters is_test = 0 so held-out test spectra never enter anchor conditioning.
        First tries the anchor_spectra table. If empty (not yet populated),
        falls back to selecting the first non-test MS2 spectrum for each anchor molecule.
        """
        con = sqlite3.connect(
            f"file:{self.db_path}?mode=ro",
            uri=True,
            check_same_thread=False
        )
        cur = con.cursor()

        # Check if anchor_spectra table has data
        cur.execute("SELECT COUNT(*) FROM anchor_spectra")
        anchor_count = cur.fetchone()[0]

        if anchor_count > 0:
            # Use pre-selected anchor spectra
            cur.execute("""
                SELECT
                    a.anchor_molecule_id,
                    a.spectrum_id,
                    s.peaks_json,
                    s.collision_energy,
                    s.is_nce,
                    s.ion_mode,
                    s.adduct,
                    s.precursor_mz,
                    m.smiles
                FROM anchor_spectra a
                JOIN spectra s ON a.spectrum_id = s.id
                JOIN molecules m ON a.anchor_molecule_id = m.id
                WHERE s.is_test = 0
                ORDER BY a.anchor_molecule_id
            """)
        else:
            # Fallback: select the first MS2 spectrum for each anchor molecule
            # Uses ROW_NUMBER() for efficient windowed selection (SQLite 3.25+)
            cur.execute("""
                WITH first_spectrum AS (
                    SELECT
                        id,
                        molecule_id,
                        peaks_json,
                        collision_energy,
                        is_nce,
                        ion_mode,
                        adduct,
                        precursor_mz,
                        ROW_NUMBER() OVER (PARTITION BY molecule_id ORDER BY id) as rn
                    FROM spectra
                    WHERE ms_level = 2 AND is_test = 0
                )
                SELECT
                    m.id as anchor_molecule_id,
                    fs.id as spectrum_id,
                    fs.peaks_json,
                    fs.collision_energy,
                    fs.is_nce,
                    fs.ion_mode,
                    fs.adduct,
                    fs.precursor_mz,
                    m.smiles
                FROM molecules m
                JOIN first_spectrum fs ON fs.molecule_id = m.id AND fs.rn = 1
                WHERE m.is_anchor = 1
                ORDER BY m.id
            """)

        anchors = []
        for row in cur.fetchall():
            (anchor_mol_id, spec_id, peaks_json, collision_energy, is_nce,
             ion_mode, adduct, precursor_mz, smiles) = row
            adduct = ADDUCT_SYNONYMS.get(adduct, adduct)

            try:
                peaks = json.loads(peaks_json)
            except Exception:
                continue

            # Parse ion mode
            if ion_mode is not None and str(ion_mode).lower() in ('positive', 'pos', '+', '1'):
                ion_mode_idx = 1
            else:
                ion_mode_idx = 0

            anchors.append({
                'anchor_molecule_id': anchor_mol_id,
                'spectrum_id': spec_id,
                'peaks': peaks,
                'collision_energy': float(collision_energy) if collision_energy else 0.0,
                'is_nce': int(is_nce) if is_nce is not None else 0,
                'ion_mode': ion_mode_idx,
                'adduct': adduct,
                'precursor_mz': float(precursor_mz) if precursor_mz else 0.0,
                'smiles': smiles
            })

        con.close()
        return anchors


def collate_fn(batch: List[Dict]) -> Dict:
    """
    Collate function for DataLoader.

    Infers tensor dimensions dynamically from the batch items rather than
    using hardcoded values. This allows the collate function to adapt to
    different dataset configurations (e.g., varying atom_types, fingerprint dims).

    Args:
        batch: List of samples from dataset
    
Legacy status: this module-level function is NOT called by train.py, evaluate_model.py,
or predictor.py; all reported training and evaluation results use
`SpectrumDataset.get_collate_fn()`, which pads to fixed `max_peaks` (100). Retained
for backward compatibility of external imports; prefer `dataset.get_collate_fn()`.
"""
    # Get max peaks in batch
    max_peaks = max(item['num_peaks'] for item in batch)
    batch_size = len(batch)

    # Infer dimensions dynamically from batch items
    fp_dim = next((item['fingerprint'].shape[0] for item in batch if item['fingerprint'] is not None), 0)
    num_atom_types = next((item['atom_counts'].shape[-1] for item in batch if item['atom_counts'] is not None), 0)
    adduct_targets_dim = next((item['adduct_targets'].shape[-1] for item in batch if item['adduct_targets'] is not None), 0)

    # Initialize tensors
    mz = torch.zeros(batch_size, max_peaks)
    intensity = torch.zeros(batch_size, max_peaks)
    collision_energy = torch.zeros(batch_size)
    is_nce = torch.zeros(batch_size)
    ion_mode = torch.zeros(batch_size, dtype=torch.long)
    adduct_index = torch.zeros(batch_size, dtype=torch.long)
    adduct_known_mask = torch.ones(batch_size, dtype=torch.bool)  # Default True, set to False for Unknown
    precursor_mz_tensor = torch.zeros(batch_size)
    adduct_strs = [''] * batch_size
    original_adduct_strs = [''] * batch_size
    precursor_mask = torch.zeros(batch_size, max_peaks)

    # Padding mask: True = valid peak, False = padding
    # Used by transformer to ignore padding positions
    peak_mask = torch.zeros(batch_size, max_peaks, dtype=torch.bool)

    # Optional targets
    fingerprint = torch.zeros(batch_size, fp_dim) if fp_dim > 0 else None
    has_fingerprint = torch.zeros(batch_size, dtype=torch.bool)
    has_fragment_tree = torch.zeros(batch_size, dtype=torch.bool)

    atom_counts = torch.zeros(batch_size, max_peaks, num_atom_types) if num_atom_types > 0 else None
    adduct_targets = torch.zeros(batch_size, max_peaks, adduct_targets_dim) if adduct_targets_dim > 0 else None
    parent_targets = torch.zeros(batch_size, max_peaks, max_peaks)
    explained_peak_mask = torch.zeros(batch_size, max_peaks)  # 1 = explained, 0 = unexplained
    theoretical_mz = torch.zeros(batch_size, max_peaks)  # theoretical m/z from annotated formula+ion

    num_peaks = torch.zeros(batch_size, dtype=torch.long)
    spectrum_ids = []
    molecule_ids = []
    instrument_types = ['other'] * batch_size

    for i, item in enumerate(batch):
        N = item['num_peaks']
        num_peaks[i] = N

        mz[i, :N] = item['mz'][:N]
        intensity[i, :N] = item['intensity'][:N]
        collision_energy[i] = item['collision_energy']
        is_nce[i] = item['is_nce']
        ion_mode[i] = item['ion_mode']
        adduct_index[i] = item['adduct_index']
        adduct_known_mask[i] = item.get('has_adduct_known', True)
        precursor_mz_tensor[i] = item.get('precursor_mz', 0.0)
        adduct_strs[i] = item.get('adduct', '')
        adduct_strs[i] = ADDUCT_SYNONYMS.get(adduct_strs[i], adduct_strs[i])
        original_adduct_strs[i] = item.get('original_adduct', '') or adduct_strs[i]
        original_adduct_strs[i] = ADDUCT_SYNONYMS.get(
            original_adduct_strs[i], original_adduct_strs[i])
        precursor_mask[i, :N] = item['precursor_mask'][:N]
        peak_mask[i, :N] = True  # Mark valid peaks

        # Apply peak dropout (dropped peaks invisible to attention)
        for di in item.get('dropped_peak_indices', []):
            if di < max_peaks:
                peak_mask[i, di] = False

        spectrum_ids.append(item['spectrum_id'])
        molecule_ids.append(item['molecule_id'])

        instrument_types[i] = item.get('instrument_type', 'other')

        # Fingerprint
        if fingerprint is not None and item['fingerprint'] is not None:
            fingerprint[i] = item['fingerprint']
            has_fingerprint[i] = True

        # Fragment tree targets
        if item['has_fragment_tree']:
            has_fragment_tree[i] = True

        # Copy atom_counts and explained_peak_mask if available
        # (includes full fragment tree AND fallback from DB precursor formula)
        if atom_counts is not None and item['atom_counts'] is not None:
            atom_counts[i, :N] = item['atom_counts'][:N]
        if item['explained_peak_mask'] is not None:
            explained_peak_mask[i, :N] = item['explained_peak_mask'][:N]
        if item['theoretical_mz'] is not None:
            theoretical_mz[i, :N] = item['theoretical_mz'][:N]

        # Only copy adduct_targets and parent_targets if full fragment tree available
        if item['has_fragment_tree']:
            if adduct_targets is not None and item['adduct_targets'] is not None and item['adduct_targets'].shape[-1] > 0:
                # Resize if needed
                ad = item['adduct_targets'][:N]
                if ad.shape[-1] != adduct_targets_dim:
                    # Resize to match
                    if ad.shape[-1] < adduct_targets_dim:
                        ad = torch.nn.functional.pad(ad, (0, adduct_targets_dim - ad.shape[-1]))
                    else:
                        ad = ad[:, :adduct_targets_dim]
                adduct_targets[i, :N] = ad
            if item['parent_targets'] is not None:
                parent_targets[i, :N, :N] = item['parent_targets'][:N, :N]

    return {
        'mz': mz,
        'intensity': intensity,
        'collision_energy': collision_energy,
        'is_nce': is_nce,
        'ion_mode': ion_mode,
        'adduct_index': adduct_index,
        'adduct_known_mask': adduct_known_mask,
        'precursor_mask': precursor_mask,
        'peak_mask': peak_mask,  # True = valid peak, False = padding
        'fingerprint': fingerprint,
        'has_fingerprint': has_fingerprint,
        'atom_counts': atom_counts,
        'adduct_targets': adduct_targets,
        'parent_targets': parent_targets,
        'explained_peak_mask': explained_peak_mask,
        'theoretical_mz': theoretical_mz,
        'has_fragment_tree': has_fragment_tree,
        'num_peaks': num_peaks,
        'spectrum_ids': spectrum_ids,
        'molecule_ids': molecule_ids,
        'precursor_mz': precursor_mz_tensor,
        'adduct': adduct_strs,
        'original_adduct': original_adduct_strs,
        'instrument_types': instrument_types,
    }


if __name__ == '__main__':
    # Quick test
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--db', default='data/database/spectraverse-with-anchor.db')
    parser.add_argument('--config', default='data/configs/dataset_config.json')
    parser.add_argument('--split', default='train')
    parser.add_argument('--max-peaks', type=int, default=500)
    parser.add_argument('--fragment-cache', default='data/processed/fragment-tree-cache')
    parser.add_argument('--use-cache', action='store_true')
    args = parser.parse_args()

    print(f"Loading dataset from {args.db}")
    print(f"Config: {args.config}")
    print(f"Split: {args.split}")
    print(f"Max peaks: {args.max_peaks}")
    print(f"Use fragment cache: {args.use_cache}")

    dataset = SpectrumDataset(
        db_path=args.db,
        config_path=args.config,
        split=args.split,
        max_peaks=args.max_peaks,
        fragment_cache_dir=args.fragment_cache if args.use_cache else None,
        use_fragment_cache=args.use_cache,
    )

    print(f"Dataset size: {len(dataset)}")

    # Get a sample
    sample = dataset[0]
    print("\nSample keys:", list(sample.keys()))
    print(f"mz shape: {sample['mz'].shape}")
    print(f"intensity shape: {sample['intensity'].shape}")
    print(f"collision_energy: {sample['collision_energy']}")
    print(f"ion_mode: {sample['ion_mode']}")
    print(f"adduct_index: {sample['adduct_index']}")
    print(f"precursor_mask shape: {sample['precursor_mask'].shape}")
    print(f"num_peaks: {sample['num_peaks']}")
    print(f"has_fragment_tree: {sample['has_fragment_tree']}")
    print(f"has_fingerprint: {sample['has_fingerprint']}")

    # Get anchor spectra
    anchors = dataset.get_anchor_spectra()
    print(f"\nAnchor spectra: {len(anchors)}")
    if anchors:
        print(f"First anchor: {anchors[0]}")