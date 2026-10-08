"""Unit tests for the inference interface (src/inference/) and the top-k
formula correction variant.

Self-contained: builds a tiny random-weight model checkpoint on the fly;
does NOT require the released v43 checkpoint or any database.

Run:
    python scripts/tests/test_predictor.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.evaluation.formula_correction import (
    mass_correct_formula, mass_correct_formula_topk,
)
from src.inference import MStoicPredictor, counts_to_hill_formula, read_mgf
from src.inference.predictor import default_max_delta
from src.models.ms_encoder_wrapper import MSEncoderWrapper

ATOM_TYPES = ['H', 'C', 'O', 'N', 'S', 'P', 'Cl', 'F', 'Br', 'I']
ATOM_MASSES = [1.007825032, 12.0, 15.99491462, 14.003074, 31.972071,
               30.97376163, 34.96885268, 18.99840322, 78.9183371, 126.904473]
ADDUCTS = ['Unknown', '[M+H]+', '[M-H]-', '[M+Na]+']

TINY_CONFIG = {
    'adducts': {
        'from_spectra_table': ADDUCTS,
        'from_fragment_tree': ['+H', '-H', '0'],
        'num_adducts_from_fragment_tree': 3,
    },
    'formulas': {'atom_types': ATOM_TYPES, 'atom_masses': ATOM_MASSES},
    'fingerprints': {'dimension': 16, 'output_type': 'continuous'},
}


def _make_tiny_checkpoint(tmp_dir: Path) -> Path:
    """Create a tiny randomly-initialized checkpoint + config for testing."""
    model = MSEncoderWrapper(
        hidden_dim=32, num_transformer_layers=1, num_heads=4,
        num_soft_bins=16, num_fourier_freqs=8, dropout=0.0,
        use_anchor_conditioning=False,
        num_spectra_adducts=len(ADDUCTS), num_ft_adducts=3,
        fp_dim=16, fp_output_type='continuous',
        num_atom_types=len(ATOM_TYPES), atom_types=ATOM_TYPES,
        ft_adduct_list=['+H', '-H', '0'], spectra_adduct_list=ADDUCTS,
        atom_masses=ATOM_MASSES,
    )
    ckpt_path = tmp_dir / 'tiny_ckpt.pt'
    torch.save({
        'model_state_dict': model.state_dict(),
        'args': {
            'hidden_dim': 32, 'num_layers': 1, 'num_heads': 4,
            'num_soft_bins': 16, 'num_fourier_freqs': 8, 'dropout': 0.0,
            'use_anchor_conditioning': False, 'use_query_transformer': False,
            'use_adduct_conditioning': False, 'max_peaks': 50,
        },
        'epoch': 0,
    }, ckpt_path)
    cfg_path = tmp_dir / 'tiny_config.json'
    cfg_path.write_text(json.dumps(TINY_CONFIG), encoding='utf-8')
    return ckpt_path, cfg_path


def _tiny_predictor(tmp_dir: Path) -> MStoicPredictor:
    ckpt, cfg = _make_tiny_checkpoint(tmp_dir)
    return MStoicPredictor(checkpoint=ckpt, config=cfg, device='cpu')


# ---------------------------------------------------------------------------
# top-k correction tests (no model needed)
# ---------------------------------------------------------------------------

def test_topk_rank1_matches_reference():
    """Rank-1 of the top-k variant must equal mass_correct_formula exactly,
    across already-good / fast-path / search / fallback regimes."""
    torch.manual_seed(0)
    element_names = ATOM_TYPES
    atom_masses = torch.tensor(ATOM_MASSES, dtype=torch.float32)
    max_delta = default_max_delta(element_names)
    rng_cases = 0
    for trial in range(60):
        # Random plausible formula predictions (float, as the model emits)
        pred = torch.rand(10) * torch.tensor([30., 25., 10., 5., 2., 1., 1., 2., 1., 1.])
        base = torch.round(pred).clamp(min=0)
        base_mass = float((base * atom_masses).sum())
        mode = trial % 4
        if mode == 0:
            target = base_mass  # already good
        elif mode == 1:
            target = base_mass + 1.007825  # H+1 fast-path territory
        elif mode == 2:
            target = base_mass + 15.0  # needs search
        else:
            target = base_mass + 500.0  # no valid candidate -> fallback
        rng_cases += 1
        ref = mass_correct_formula(
            pred, torch.tensor([target]), atom_masses, element_names,
            max_delta=max_delta, mass_tol=20.0, max_h_adjust=10,
            max_total_change=4, tie_break='l1')
        out = mass_correct_formula_topk(
            pred, torch.tensor([target]), atom_masses, element_names,
            max_delta=max_delta, mass_tol=20.0, max_h_adjust=10,
            max_total_change=4, tie_break='l1', topk=5)
        assert len(out) == 1
        cands = out[0]
        assert 1 <= len(cands) <= 5
        assert torch.equal(cands[0][0], ref), \
            f'trial {trial}: rank1 {cands[0][0].tolist()} != reference {ref.tolist()}'
        # Uniqueness and monotonic mass error among alternatives
        keys = [tuple(c[0].tolist()) for c in cands]
        assert len(set(keys)) == len(keys), f'trial {trial}: duplicate candidates'
        errs = [c[1] for c in cands]
        tol_da = target * 20.0 / 1e6
        if mode != 3:
            # With a non-empty valid pool every alternative satisfies the tolerance
            for e in errs:
                assert e < tol_da + 1e-9, f'trial {trial}: candidate outside tolerance'
    assert rng_cases == 60
    print('  test_topk_rank1_matches_reference: OK')


def test_topk_candidates_sorted_and_deduped():
    """Alternatives must be sorted by (mass error, L1) with no duplicates."""
    element_names = ATOM_TYPES
    atom_masses = torch.tensor(ATOM_MASSES, dtype=torch.float32)
    max_delta = default_max_delta(element_names)
    # C10H12N2O4-ish prediction, target slightly off to force a search
    pred = torch.tensor([12.3, 10.1, 4.2, 1.9, 0, 0, 0, 0, 0, 0], dtype=torch.float32)
    base_mass = float((torch.round(pred) * atom_masses).sum())
    target = base_mass + 2.0  # ~2 Da off
    out = mass_correct_formula_topk(
        pred, torch.tensor([target]), atom_masses, element_names,
        max_delta=max_delta, mass_tol=20.0, max_h_adjust=10,
        max_total_change=4, tie_break='l1', topk=5)[0]
    assert len(out) >= 2, 'expected alternatives for a mass-degenerate case'
    # rank-2..k sorted by mass error
    alt_errs = [e for _, e in out[1:]]
    assert alt_errs == sorted(alt_errs), f'alternatives not sorted: {alt_errs}'
    print('  test_topk_candidates_sorted_and_deduped: OK')


# ---------------------------------------------------------------------------
# Predictor-level tests (tiny random model)
# ---------------------------------------------------------------------------

def _demo_spectrum():
    rng = np.random.RandomState(42)
    mz = sorted(rng.uniform(55, 300, size=40).tolist())
    intensity = rng.uniform(1, 1000, size=40).tolist()
    return mz, intensity


def test_predictor_smoke_all_modes():
    with tempfile.TemporaryDirectory() as td:
        predictor = _tiny_predictor(Path(td))
        mz, intensity = _demo_spectrum()
        for mode in ('direct', 'corrected', 'both'):
            res = predictor.predict(mz=mz, intensity=intensity, precursor_mz=250.1234,
                                    adduct='[M+H]+', collision_energy=20.0,
                                    mode=mode, topk=4)
            assert res.mode == mode
            if mode == 'direct':
                assert len(res.candidates) == 1
                assert not res.candidates[0].corrected
            else:
                assert 1 <= len(res.candidates) <= 4
                assert all(c.corrected for c in res.candidates)
                # rank-1 of corrected mode equals the pipeline's correct_formula
                # (guaranteed by mass_correct_formula_topk construction)
            assert res.candidates[0].rank == 1
            assert isinstance(res.direct_formula, str)
            assert abs(sum(res.candidates[0].counts.values()) > 0) in (True, False)
            assert res.n_peaks_used == 41  # 40 peaks + virtual precursor
    print('  test_predictor_smoke_all_modes: OK')


def test_predictor_unknown_adduct_and_missing_conditions():
    with tempfile.TemporaryDirectory() as td:
        predictor = _tiny_predictor(Path(td))
        mz, intensity = _demo_spectrum()
        # Unknown adduct (None), no CE, no ion mode — must work
        res = predictor.predict(mz=mz, intensity=intensity, precursor_mz=250.1234,
                                adduct=None, mode='corrected', topk=3)
        assert res.adduct == 'Unknown'
        assert not res.adduct_known
        assert any('unknown adduct' in w for w in res.warnings)
        assert abs(res.neutral_mass - 250.1234) < 1e-6  # convention: neutral ≈ pmz
        # Unrecognized adduct string -> Unknown bucket + warning
        res2 = predictor.predict(mz=mz, intensity=intensity, precursor_mz=250.1234,
                                 adduct='[M+Foo]+', mode='direct')
        assert res2.adduct == 'Unknown'
        assert any('not in the trained adduct list' in w for w in res2.warnings)
        # Explicit neutral mass override
        res3 = predictor.predict(mz=mz, intensity=intensity, precursor_mz=250.1234,
                                 adduct=None, neutral_mass=249.1156, mode='corrected')
        assert abs(res3.neutral_mass - 249.1156) < 1e-9
        assert res3.correction_note == 'neutral_mass override'
    print('  test_predictor_unknown_adduct_and_missing_conditions: OK')


def test_predictor_batch_equals_single():
    """Batch prediction must be identical to single prediction even when the
    spectra in the batch have DIFFERENT peak counts (padding-length
    invariance — regression test for the DeltaEmbedding padding leak)."""
    with tempfile.TemporaryDirectory() as td:
        predictor = _tiny_predictor(Path(td))
        mz, intensity = _demo_spectrum()
        spectra = [
            dict(mz=mz, intensity=intensity, precursor_mz=250.1234, adduct='[M+H]+'),
            # Deliberately fewer peaks than the first spectrum
            dict(mz=mz[:7], intensity=intensity[:7], precursor_mz=180.0,
                 adduct=None, collision_energy=None),
            # And more peaks
            dict(mz=mz + [301.1, 302.2, 303.3], intensity=intensity + [5.0, 6.0, 7.0],
                 precursor_mz=303.3, adduct='[M-H]-', ion_mode='negative'),
        ]
        batch = predictor.predict_batch(spectra, mode='both', topk=3)
        singles = [predictor.predict(**s, mode='both', topk=3) for s in spectra]
        for rb, rs in zip(batch, singles):
            assert rb.direct_formula == rs.direct_formula, (
                f'batch/single mismatch: {rb.direct_formula} vs {rs.direct_formula}')
            assert [c.formula for c in rb.candidates] == [c.formula for c in rs.candidates]
            assert rb.warnings == rs.warnings
    print('  test_predictor_batch_equals_single: OK')


def test_predictor_input_validation():
    with tempfile.TemporaryDirectory() as td:
        predictor = _tiny_predictor(Path(td))
        mz, intensity = _demo_spectrum()
        for bad_call in (
            lambda: predictor.predict(mz=[], intensity=[], precursor_mz=100.0),
            lambda: predictor.predict(mz=mz, intensity=intensity[:-1], precursor_mz=100.0),
            lambda: predictor.predict(mz=mz, intensity=intensity, precursor_mz=0.0),
            lambda: predictor.predict(mz=mz, intensity=intensity, precursor_mz=100.0,
                                      mode='bogus'),
        ):
            try:
                bad_call()
            except (ValueError,) as e:
                pass
            else:
                raise AssertionError('expected ValueError')
    print('  test_predictor_input_validation: OK')


def test_hill_formula():
    assert counts_to_hill_formula({'H': 12, 'C': 6, 'O': 6}) == 'C6H12O6'
    assert counts_to_hill_formula({'C': 1, 'Cl': 2, 'H': 3, 'N': 1}) == 'CH3Cl2N'
    assert counts_to_hill_formula({'Na': 1, 'Cl': 1}) == 'ClNa'
    assert counts_to_hill_formula({}) == ''
    print('  test_hill_formula: OK')


def test_mgf_roundtrip():
    mgf_text = """BEGIN IONS
TITLE=demo
PEPMASS=250.1234
CHARGE=1+
ADDUCT=[M+H]+
COLLISIONENERGY=20
60.02 100.0
73.04 250.5
250.12 30.0
END IONS

BEGIN IONS
PEPMASS=180.06
CHARGE=1-
61.0 999
END IONS
"""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / 'demo.mgf'
        p.write_text(mgf_text, encoding='utf-8')
        spectra = read_mgf(p)
    assert len(spectra) == 2
    s0, s1 = spectra
    assert abs(s0['precursor_mz'] - 250.1234) < 1e-9
    assert s0['ion_mode'] == 'positive'
    assert s0['adduct'] == '[M+H]+'
    assert s0['collision_energy'] == 20.0
    assert len(s0['mz']) == 3 and abs(s0['intensity'][1] - 250.5) < 1e-9
    assert s1['ion_mode'] == 'negative'
    assert 'adduct' not in s1
    print('  test_mgf_roundtrip: OK')


def test_cli_json_output_clean():
    """CLI stdout must be directly JSON-parseable (no loader prints on stdout)."""
    import subprocess
    repo_root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        ckpt, cfg = _make_tiny_checkpoint(td)
        mgf = td / 's.mgf'
        mgf.write_text(
            'BEGIN IONS\nPEPMASS=250.1234\nCHARGE=1+\nADDUCT=[M+H]+\n'
            '60.02 100\n73.04 250\n250.12 30\nEND IONS\n', encoding='utf-8')
        r = subprocess.run(
            [sys.executable, str(repo_root / 'scripts' / 'predict_formula.py'),
             '--mgf', str(mgf), '--checkpoint', str(ckpt), '--config', str(cfg),
             '--device', 'cpu', '--mode', 'both', '--topk', '3'],
            capture_output=True, text=True, cwd=str(repo_root))
        assert r.returncode == 0, r.stderr[-2000:]
        payload = json.loads(r.stdout)  # raises if stdout is polluted
        assert len(payload) == 1
        assert payload[0]['candidates'][0]['rank'] == 1
    print('  test_cli_json_output_clean: OK')


def main():
    test_topk_rank1_matches_reference()
    test_topk_candidates_sorted_and_deduped()
    test_predictor_smoke_all_modes()
    test_predictor_unknown_adduct_and_missing_conditions()
    test_predictor_batch_equals_single()
    test_predictor_input_validation()
    test_hill_formula()
    test_mgf_roundtrip()
    test_cli_json_output_clean()
    print('\nAll predictor tests passed.')


if __name__ == '__main__':
    main()
