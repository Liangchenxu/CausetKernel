import unittest

import numpy as np

from src.ppwave_sprinkling import sprinkle_ppwave_diamond_4d_chunked
from src.v2_weyl_probes import _exp06_geometry_v2, extract_v7_jac_parity_fast_v2
from src.weyl_probes import _exp06_geometry, extract_v7_jac_parity_fast


class V2WeylProbeRegressionTest(unittest.TestCase):
    def test_sparse_geometry_matches_dense_geometry(self) -> None:
        D, _ = sprinkle_ppwave_diamond_4d_chunked(
            500, omega=1.215, seed=20261230, device="cpu", check=True
        )
        dense = _exp06_geometry(D, waist_frac=0.50)
        sparse = _exp06_geometry_v2(D, waist_frac=0.50)
        self.assertTrue(np.array_equal(dense[5], sparse[5]))
        self.assertTrue(np.array_equal(dense[4], sparse[4]))
        self.assertTrue(np.array_equal(dense[1], sparse[1]))
        self.assertTrue(np.array_equal(dense[2], sparse[2]))
        self.assertTrue(np.array_equal(
            D.sum(axis=0, dtype=np.int64), sparse[6]
        ))
        self.assertTrue(np.array_equal(
            D.sum(axis=1, dtype=np.int64), sparse[7]
        ))

    def test_v2_v7_matches_v1_on_cpu_fallback(self) -> None:
        D, _ = sprinkle_ppwave_diamond_4d_chunked(
            400, omega=1.215, seed=20261231, device="cpu", check=True
        )
        v1 = extract_v7_jac_parity_fast(D, waist_frac=0.50, device="cpu")
        v2 = extract_v7_jac_parity_fast_v2(D, waist_frac=0.50, device="cpu")
        self.assertTrue(np.array_equal(v1["waist_idx"], v2["waist_idx"]))
        self.assertLess(np.max(np.abs(np.asarray(v1["mu"]) - np.asarray(v2["mu"]))), 1.0e-13)
        for key in ("petrov_skew", "I2", "I3", "J3"):
            a = float(v1["features"][key])
            b = float(v2["features"][key])
            self.assertLess(abs(a - b) / max(abs(a), 1.0e-15), 1.0e-13)


if __name__ == "__main__":
    unittest.main()
