"""Unit tests for the N -> inf two-class mean-field fluid solver and Proposition 2."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.mean_field_solver import solve_fluid_p2c


class TestMeanFieldSolver(unittest.TestCase):
    def test_conservation_and_proposition2_bounds(self) -> None:
        res_oracle = solve_fluid_p2c(
            alpha_S=0.3, mu_F=1.0, mu_S=0.2, rho=0.80, gamma=0.00, dispatch="sed"
        )
        res_floor = solve_fluid_p2c(
            alpha_S=0.3, mu_F=1.0, mu_S=0.2, rho=0.80, gamma=0.05, dispatch="sed"
        )
        res_uniform = solve_fluid_p2c(
            alpha_S=0.3, mu_F=1.0, mu_S=0.2, rho=0.80, gamma=1.00, dispatch="sq"
        )
        res_pruned = solve_fluid_p2c(
            alpha_S=0.3, mu_F=1.0, mu_S=0.2, rho=0.80, gamma=0.00, dispatch="sed", qS_override=0.0
        )

        for r in (res_oracle, res_floor, res_uniform, res_pruned):
            self.assertLess(r.residual, 1e-8)
            self.assertEqual(r.sF[0], 1.0)
            self.assertEqual(r.sS[0], 1.0)

        for i in range(1, 25):
            self.assertLessEqual(res_oracle.sF[i], res_oracle.sF_prop2_tight[i] + 1e-12)
            self.assertLessEqual(
                res_oracle.sF_prop2_tight[i], res_oracle.sF_prop2_loose[i] + 1e-12
            )

        # Strict improvement of tight bound over loose bound for i > r (= 5)
        self.assertLess(res_oracle.sF_prop2_tight[6], res_oracle.sF_prop2_loose[6])
        self.assertLess(res_oracle.sF_prop2_tight[7], res_oracle.sF_prop2_loose[7])

        # Quantile ordering under 5x skew, rho=0.80
        self.assertLess(res_pruned.p99_W, res_oracle.p99_W)
        self.assertLess(res_oracle.p99_W, res_floor.p99_W)
        self.assertLess(res_floor.p99_W, res_uniform.p99_W)

    def test_proposition1_instability_raises(self) -> None:
        with self.assertRaises(ValueError):
            solve_fluid_p2c(alpha_S=0.3, mu_F=1.0, mu_S=0.1, rho=0.80, gamma=0.80, dispatch="sed")


if __name__ == "__main__":
    unittest.main()
