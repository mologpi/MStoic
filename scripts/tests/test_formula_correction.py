"""
Unit tests for formula correction functions.
"""

import sys
import os
import unittest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from evaluation.formula_correction import (
    mass_correct_formula,
    mass_correct_formula_greedy,
    correct_formula,
)


class TestFormulaCorrection(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.element_names = ["C", "H", "O", "N", "S", "P", "Cl", "F", "Br", "I"]
        # Approximate monoisotopic masses
        cls.atom_masses = torch.tensor(
            [12.0000, 1.0078, 15.9949, 14.0031, 31.9721,
             30.9738, 34.9689, 18.9984, 78.9183, 126.9045],
            dtype=torch.float32,
        )

    def _mass_of(self, counts):
        return (counts.float() * self.atom_masses).sum().item()

    # ------------------------------------------------------------------
    # Basic functionality
    # ------------------------------------------------------------------

    def test_already_correct(self):
        """If base already matches mass, return base unchanged."""
        counts = torch.tensor([6.0, 12.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        target = self._mass_of(torch.tensor([6, 12, 6, 0, 0, 0, 0, 0, 0, 0]))
        corrected = mass_correct_formula(
            counts, target, self.atom_masses, self.element_names,
            max_delta=1, mass_tol=50.0,
        )
        expected = torch.tensor([6, 12, 6, 0, 0, 0, 0, 0, 0, 0])
        self.assertTrue(torch.equal(corrected, expected))

    def test_simple_h_adjustment(self):
        """Under-predicted H should be corrected via H complement."""
        # True formula: C6H12O6 (glucose)
        true_counts = torch.tensor([6, 12, 6, 0, 0, 0, 0, 0, 0, 0])
        target_mass = self._mass_of(true_counts)

        # Model slightly under-predicts H
        pred = torch.tensor([6.0, 11.2, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        corrected = mass_correct_formula(
            pred, target_mass, self.atom_masses, self.element_names,
            max_delta=1, mass_tol=50.0, max_h_adjust=5,
        )
        self.assertTrue(torch.equal(corrected, true_counts),
                        f"Expected {true_counts.tolist()}, got {corrected.tolist()}")

    def test_c_adjustment_plus_h_complement(self):
        """Under-predicted C should trigger +1 C, H recomputed."""
        true_counts = torch.tensor([6, 12, 6, 0, 0, 0, 0, 0, 0, 0])
        target_mass = self._mass_of(true_counts)

        # Model under-predicts C by 1, over-predicts H by 1
        pred = torch.tensor([5.2, 13.1, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        corrected = mass_correct_formula(
            pred, target_mass, self.atom_masses, self.element_names,
            max_delta=1, mass_tol=50.0, max_h_adjust=5,
        )
        self.assertTrue(torch.equal(corrected, true_counts),
                        f"Expected {true_counts.tolist()}, got {corrected.tolist()}")

    def test_negative_counts_clamped(self):
        """Correction should never produce negative element counts."""
        true_counts = torch.tensor([1, 4, 0, 0, 0, 0, 0, 0, 0, 0])  # CH4
        target_mass = self._mass_of(true_counts)

        # Model predicts C near 0, might suggest -1
        pred = torch.tensor([0.3, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        corrected = mass_correct_formula(
            pred, target_mass, self.atom_masses, self.element_names,
            max_delta=1, mass_tol=50.0, max_h_adjust=5,
        )
        self.assertTrue((corrected >= 0).all())

    def test_no_h_element_list(self):
        """Graceful handling when H is not in element list."""
        elements = ["C", "O", "N"]
        masses = torch.tensor([12.0, 16.0, 14.0])
        pred = torch.tensor([6.0, 6.0, 0.0])
        target = 6 * 12.0 + 6 * 16.0  # C6O6
        corrected = mass_correct_formula(
            pred, target, masses, elements, max_delta=1, mass_tol=50.0,
        )
        self.assertTrue((corrected >= 0).all())

    # ------------------------------------------------------------------
    # Batch mode
    # ------------------------------------------------------------------

    def test_batch_processing(self):
        """Batch of 3 samples should each be corrected independently."""
        true_counts = torch.tensor([
            [6, 12, 6, 0, 0, 0, 0, 0, 0, 0],
            [2, 6, 1, 0, 0, 0, 0, 0, 0, 0],   # ethanol-ish
            [10, 8, 0, 0, 0, 0, 0, 0, 0, 0],  # naphthalene-ish
        ])
        targets = (true_counts.float() * self.atom_masses).sum(dim=1)

        # Slightly perturbed predictions
        preds = true_counts.float() + torch.randn_like(true_counts.float()) * 0.3

        corrected = mass_correct_formula(
            preds, targets, self.atom_masses, self.element_names,
            max_delta=1, mass_tol=50.0, max_h_adjust=5,
        )

        for i in range(3):
            mass_err = abs(self._mass_of(corrected[i]) - targets[i].item())
            ppm_err = mass_err / targets[i].item() * 1e6
            self.assertLess(ppm_err, 50.0,
                            f"Sample {i}: mass error {mass_err:.6f} Da ({ppm_err:.2f} ppm) exceeds tolerance")

    # ------------------------------------------------------------------
    # Greedy variant
    # ------------------------------------------------------------------

    def test_greedy_matches_full_on_simple_cases(self):
        """Greedy should often match full search on easy cases."""
        true_counts = torch.tensor([6, 12, 6, 0, 0, 0, 0, 0, 0, 0])
        target_mass = self._mass_of(true_counts)
        pred = torch.tensor([6.0, 11.2, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        full = mass_correct_formula(
            pred, target_mass, self.atom_masses, self.element_names,
            max_delta=1, mass_tol=50.0, max_h_adjust=5,
        )
        greedy = mass_correct_formula_greedy(
            pred, target_mass, self.atom_masses, self.element_names,
            mass_tol=50.0, max_h_adjust=5,
        )
        self.assertTrue(torch.equal(full, greedy))

    # ------------------------------------------------------------------
    # Unified wrapper
    # ------------------------------------------------------------------

    def test_auto_strategy_picks_full(self):
        """Auto should pick full search for K=10, max_delta=1 (space=19683)."""
        true_counts = torch.tensor([6, 12, 6, 0, 0, 0, 0, 0, 0, 0])
        target_mass = self._mass_of(true_counts)
        pred = torch.tensor([6.0, 11.2, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        corrected = correct_formula(
            pred, target_mass, self.atom_masses, self.element_names,
            strategy="auto", max_delta=1, mass_tol=50.0,
        )
        self.assertTrue(torch.equal(corrected, true_counts))

    def test_per_element_max_delta(self):
        """max_delta as list: C allowed ±2, others ±1."""
        true_counts = torch.tensor([6, 12, 6, 0, 0, 0, 0, 0, 0, 0])
        target_mass = self._mass_of(true_counts)

        # Under-predict C by 2, H exact, O exact
        pred = torch.tensor([4.2, 12.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        # With per-element delta (C=2, others=1) → C can go 4→6
        max_deltas = [2, 0, 1, 1, 1, 1, 1, 1, 1, 1]  # H entry ignored
        corrected_list = mass_correct_formula(
            pred, target_mass, self.atom_masses, self.element_names,
            max_delta=max_deltas, mass_tol=50.0, max_h_adjust=10,
        )
        self.assertTrue(torch.equal(corrected_list, true_counts))

        # Without per-element delta (max_delta=1) → result differs
        corrected_scalar = mass_correct_formula(
            pred, target_mass, self.atom_masses, self.element_names,
            max_delta=1, mass_tol=50.0, max_h_adjust=10,
        )
        self.assertFalse(torch.equal(corrected_scalar, true_counts))

    def test_per_element_max_delta_wrong_length_raises(self):
        """max_delta list with wrong length should raise ValueError."""
        # Use a pred/base that does NOT already match target mass
        # (avoid 6.5 since torch.round uses half-to-even: round(6.5)=6)
        pred = torch.tensor([6.6, 12.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        target_mass = self._mass_of(torch.tensor([6, 12, 6, 0, 0, 0, 0, 0, 0, 0]))
        with self.assertRaises(ValueError):
            mass_correct_formula(
                pred, target_mass, self.atom_masses, self.element_names,
                max_delta=[1, 1, 1], mass_tol=1.0, max_h_adjust=10,
            )

    def test_max_total_change_limits_combinations(self):
        """max_total_change should restrict sum of absolute deltas."""
        true_counts = torch.tensor([6, 12, 6, 0, 0, 0, 0, 0, 0, 0])
        target_mass = self._mass_of(true_counts)

        # Predictions off by 1 on C and 1 on O (total change = 2)
        pred = torch.tensor([5.2, 12.0, 5.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        # Without total-change limit: C+1 and O+1 should fix it
        corrected_unlimited = mass_correct_formula(
            pred, target_mass, self.atom_masses, self.element_names,
            max_delta=1, mass_tol=50.0, max_h_adjust=5,
        )
        self.assertTrue(torch.equal(corrected_unlimited, true_counts))

        # With max_total_change=1: cannot change both C and O
        # Best it can do is change one of them (+1), then H compensates
        corrected_limited = mass_correct_formula(
            pred, target_mass, self.atom_masses, self.element_names,
            max_delta=1, mass_tol=50.0, max_h_adjust=5,
            max_total_change=1,
        )
        # Should NOT be the true formula (needs 2 changes)
        self.assertFalse(torch.equal(corrected_limited, true_counts))
        # But mass should still be within tolerance
        mass = self._mass_of(corrected_limited)
        ppm_err = abs(mass - target_mass) / target_mass * 1e6
        self.assertLess(ppm_err, 1000.0)

    def test_max_total_change_greedy(self):
        """max_total_change works with greedy variant too."""
        true_counts = torch.tensor([6, 12, 6, 0, 0, 0, 0, 0, 0, 0])
        target_mass = self._mass_of(true_counts)
        pred = torch.tensor([5.2, 12.0, 5.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        corrected = mass_correct_formula_greedy(
            pred, target_mass, self.atom_masses, self.element_names,
            mass_tol=50.0, max_h_adjust=5, max_total_change=1,
        )
        mass = self._mass_of(corrected)
        ppm_err = abs(mass - target_mass) / target_mass * 1e6
        self.assertLess(ppm_err, 1000.0)

    # ------------------------------------------------------------------
    # H-aware correction extensions
    # ------------------------------------------------------------------

    def test_h_deletion(self):
        """Over-predicted H should be reduced to match target mass."""
        true_counts = torch.tensor([6, 12, 6, 0, 0, 0, 0, 0, 0, 0])
        target_mass = self._mass_of(true_counts)

        pred = torch.tensor([6.0, 13.1, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        corrected = mass_correct_formula(
            pred, target_mass, self.atom_masses, self.element_names,
            max_delta=1, mass_tol=50.0, max_h_adjust=5,
        )
        self.assertTrue(torch.equal(corrected, true_counts),
                        f"Expected {true_counts.tolist()}, got {corrected.tolist()}")

    def test_greedy_h_deletion(self):
        """Greedy variant also supports H deletion."""
        true_counts = torch.tensor([6, 12, 6, 0, 0, 0, 0, 0, 0, 0])
        target_mass = self._mass_of(true_counts)

        pred = torch.tensor([6.0, 13.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        corrected = mass_correct_formula_greedy(
            pred, target_mass, self.atom_masses, self.element_names,
            mass_tol=50.0, max_h_adjust=5,
        )
        self.assertTrue(torch.equal(corrected, true_counts),
                        f"Expected {true_counts.tolist()}, got {corrected.tolist()}")


if __name__ == "__main__":
    unittest.main()
