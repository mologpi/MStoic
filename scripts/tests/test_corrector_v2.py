"""Self-contained unit tests for corrector v2 (exact ion offsets + non-negative-H fallback).

Run from repository root:  python scripts/tests/test_corrector_v2.py
"""
import sys
import os
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.evaluation.formula_correction import (
    spectra_adduct_mass_correction,
    correct_formula,
    mass_correct_formula_greedy,
    mass_correct_formula_topk,
    corrector_mode,
)

ELS = ['H', 'C', 'O', 'N', 'S', 'P', 'Cl', 'F', 'Br', 'I']
AM = torch.tensor(
    [1.00782503223, 12.0, 15.99491462, 14.003074, 31.97207117, 30.97376158, 34.96885268, 18.99840316, 78.9183376, 126.9044719],
    dtype=torch.float32,
)


def main():
    # 1. Exact proton and electron mass physics
    m_h = 1.00782503223
    m_e = 0.000548579909
    assert abs(spectra_adduct_mass_correction('[M+H]+') - (m_h - m_e)) < 1e-12
    assert abs(spectra_adduct_mass_correction('[M-H]-') - (-(m_h - m_e))) < 1e-12
    assert abs(spectra_adduct_mass_correction('[M+Cl]-') - (34.96885268 + m_e)) < 1e-12
    assert abs(spectra_adduct_mass_correction('[M]+') - (-m_e)) < 1e-12
    # Legacy offsets preserved via context manager / flag
    assert abs(spectra_adduct_mass_correction('[M+H]+', legacy=True) - m_h) < 1e-12
    with corrector_mode(legacy=True):
        assert abs(spectra_adduct_mass_correction('[M+H]+') - m_h) < 1e-12
    assert abs(spectra_adduct_mass_correction('[M+H]+') - (m_h - m_e)) < 1e-12

    # 2. Non-negative H across full / greedy / topk under forced fallback stress
    torch.manual_seed(0)
    for n_s, scale in [(40, 80.0), (80, 30.0)]:
        raw = torch.rand(n_s, 10) * scale + 10
        tgt_m = torch.rand(n_s) * 50 + 20
        kw = dict(max_delta=[0, 2, 2, 2, 1, 1, 1, 1, 1, 1], max_total_change=4)
        r1 = correct_formula(raw, tgt_m, AM, ELS, strategy="full", tie_break="l1", **kw)
        r2 = mass_correct_formula_greedy(raw, tgt_m, AM, ELS, max_total_change=4)
        r3 = mass_correct_formula_topk(raw, tgt_m, AM, ELS, topk=5, **kw)
        assert int((r1 < 0).sum()) == 0
        assert int((r2 < 0).sum()) == 0
        for entries in r3:
            for vec, _ in entries:
                assert int((vec < 0).sum()) == 0

    # 3. corrector_mode context restores state even after use
    with corrector_mode(legacy=False):
        assert spectra_adduct_mass_correction('[M+H]+') < m_h - 0.0005

    print("All corrector v2 unit tests passed.")


if __name__ == "__main__":
    main()
