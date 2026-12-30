from __future__ import annotations

import unittest

import numpy as np
import torch

from experiments.exp12b_closure_audit import _sample_schwarzschild_volume


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA for the 20x64 audit")
class Exp12bTask2ADiamondTest(unittest.TestCase):
    def test_samples_satisfy_exact_schwarzschild_diamond_boundary(self) -> None:
        torch.backends.cuda.matmul.allow_tf32 = False
        points, audit = _sample_schwarzschild_volume(
            500, M=1.0, r0=4.0, tau_half=3.1, seed=126201,
            tau_frac=1.0, return_audit=True,
        )
        self.assertEqual(points.shape, (500, 4))
        self.assertTrue(np.isfinite(points).all())
        self.assertEqual(audit["checked"], 200)
        self.assertEqual(audit["violations"], 0)
        self.assertLessEqual(audit["max_occupied_over_dt"], 1.0)


if __name__ == "__main__":
    unittest.main()
