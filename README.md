# CausetKernel

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25864220.svg)](https://doi.org/10.5281/zenodo.25864220)
[![Preprint DOI (v1)](https://zenodo.org/badge/DOI/10.5281/zenodo.25783104.svg)](https://doi.org/10.5281/zenodo.25783104)
[![Code DOI (v1)](https://zenodo.org/badge/DOI/10.5281/zenodo.25782991.svg)](https://doi.org/10.5281/zenodo.25782991)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Coordinate-Free Electric Weyl Tidal Spectroscopy and Discrete Petrov Classification in Four-Dimensional Causal Sets**

CausetKernel is an independent, reproducible research repository for coordinate-free electric-Weyl spectral geometry and discrete Petrov classification in four-dimensional causal sets. Its central union-Jaccard parity operator **V7** reads only the Boolean causal matrix $D$, selects a permutation-invariant causal-diamond waist, projects out the combinatorial time-and-radius parity subspace, and extracts a three-dimensional tidal spectrum in FP64 (with TF32 explicitly disabled).

- **Version:** `v2.0.0` (2027-01-01)
- **Author:** Chenxu Liang (Independent Researcher)
- **ORCID:** [0009-0001-6645-8829](https://orcid.org/0009-0001-6645-8829)
- **License:** MIT

## Core Physical and Statistical Results (v2.0.0)

| Domain | Key Result | Verified Value |
|---|---|---|
| **Optical & Causal Audits** | Independent Binet BVP max relative error (Schw / SdS / RN) | `4.103e-16` / `9.808e-16` / `1.330e-15` |
| **Causal Consistency** | Transitivity & diamond-boundary violations across all audited ensembles | `0` |
| **Waist-Ellipsoid Law** | Five-spacetime origin-collapse $R^2$ (old scalar vs RNC principal-axis) | `0.8323` $\to$ `0.9846` ($\eta_{\mathrm{Jac}} = 0.9069$) |
| **Vacuum Petrov Ladder** | Blind Type N vs Type D classification accuracy ($J_3$) | `96.88%` |
| **Schwarzschild (16-seed)** | Raw $p_{\mathrm{cont}}$ (excludes $3.0$) vs denoised $\Delta_{\mathrm{amp}}$ / $\Delta I_2$ (exclude $2.0$, cover $3.0$) | `2.444 [1.977, 2.772]` vs `2.884 [2.152, 3.452]` / `2.848 [2.132, 3.402]` |
| **Analytic Optical Theorem** | Exact weak-field small-diamond anisotropy $(L_\perp - L_r)/\tau^3 \to \frac{1}{2}(M/r_0^3 - \frac{4}{3}Q^2/r_0^4) + 0\cdot\Lambda$ | $c_Q(\tau\to 0, r_0\to\infty) = 4/3$ (`1.335` at $r_0=64$; `1.39%` residual) |
| **Non-Vacuum SdS / RN** | Finite-diamond optical $c_Q$ (`R^2=0.9999`) & 8-seed `20k/4k` discrete tracking | Optical `c_Q=1.296`; SdS spread `6.204%`; RN `r=0.9804`, origin `R^2=0.9577` at `1.296`, free `1.233 [0.9910, 1.456]` |
| **High-Charge RN Petrov** | Zero-tuning blind Petrov Type-D accuracy up to $Q/M=0.95$ (`20k/4k`, 8 seeds) | `100.0%` (`32/32`; $J_{3,\mathrm{deb}} = -0.9222$ at $Q/M=0.95$) |
| **Weak-Wave Honest Budgets** | $h_0=10^{-2}$, SNR $=3$ single-diamond / $K=8$ total elements (quadrature dipole / $\Delta I_2$) | `2.494e5 / 6.279e5` (Budget B) & `2.087e5 / 5.669e5` (Budget C) |
| **Proportional Waist Scaling** | $M_w = 0.5n$ noise power law ($n \in \{20\mathrm{k}, 40\mathrm{k}, 60\mathrm{k}\}$) vs fixed-12k plateau | $\alpha = 0.7149$ ($R^2 = 0.9896$) |
| **SO(2) Polarization Invariance** | $\psi \in \{0, \pi/8, \pi/4\}$ at $n=40\mathrm{k}, M_w=20\mathrm{k}$ (dipole / $I_2$ ANOVA & Kruskal--Wallis) | Spread `0.6406%`; ANOVA $p = 0.8667 / 0.8910$; KW $p = 0.7592$ ($J_3$ $p_{\mathrm{Bonf}}=0.1055$) |
| **Pre-Registered Large-N Detection** | Independent-seed $\Omega=0.50$ (`60k/30k`, $32+32$) & $h_0=10^{-2}$ (`120k/30k`, $64+64$, $1.54\times 10^7$ elements) | SNR `4.876 / 4.885` (below $5\sigma$) & `3.628 / 3.550` ($>3.5\sigma$) |

Multi-diamond Kerr magnetic-Weyl ($B_{ab}$) reconstruction is explicitly deferred to future work.

## Publication Figures (9 Vector/PNG Figures)

All nine figures in `paper/figures/` are generated programmatically from finalized JSON outputs (`scripts/make_paper_figures.py` and `scripts/v2_make_figures_and_tables.py`):

- `fig1_waist_ellipsoid_collapse.pdf` — RNC waist-ellipsoid collapse and unified continuum audit
- `fig2_petrov_kasner_j3.pdf` — Vacuum Petrov spectroscopy on the Kasner circle
- `fig3_schwarzschild_tidal_law.pdf` — Schwarzschild tidal spectroscopy and radial axis locking
- `fig_v2_schwarzschild_16seed.pdf` — 16-seed Schwarzschild raw vs denoised exponent closure
- `fig_v2_optical_nonvacuum.pdf` — Non-vacuum SdS/RN optical theorem, 8-seed `20k/4k` tracking, and $c_Q \to 4/3$ limit
- `fig_v2_weak_wave_closure.pdf` — Weak-wave quadrature budgets and clock/waist-isolated detection SNR
- `fig_v2_apex_validation.pdf` — SO(2) polarization invariance, $M_w=0.5n$ scaling vs plateau, and high-charge RN Type-D blind test
- `fig4_boost_and_conformal_decoding.pdf` — Lorentz-boost Doppler scaling and conformal Ricci--Weyl decoding
- `fig5_baselines_and_ablation.pdf` — Six-spacetime baselines and waist-neighborhood ablation

## Environment and Reproduction

### 1. Dependencies

Install Python dependencies (PyTorch with CUDA recommended; CPU fallback supported for small-N audits):

```bash
pip install -r requirements.txt
```

### 2. Local Production, Theory Audits, and Verification

Run from the repository root with `PYTHONPATH` set to the repository root:

```bash
export PYTHONPATH="$(pwd)"

# Local v2 production & continuum theory audits (outputs saved under v2_outputs/)
python -u scripts/v2_schwarzschild_continuum.py --n-seeds 16
python -u scripts/v2_schwarzschild_summary.py --n-seeds 16
python -u scripts/v2_mixed_curvature_audit.py --optical-only
python -u scripts/v2_weak_wave_variance.py --detect-omega 0.50 --n-diamonds 24 --output-dir v2_outputs/weak_wave_detect/
python -u scripts/v2_continuum_theory_audit.py
python -u scripts/v2_referee_proofing_checks.py

# Regenerate figures, tables, LaTeX macros, and self-contained Overleaf/arXiv bundle
python -u scripts/v2_make_figures_and_tables.py
python -u scripts/v2_build_paper_macros.py
python -u scripts/v2_verify_manuscript.py
python -u scripts/v2_pack_overleaf_arxiv.py

# Run full unit test suite (29 tests)
python -m unittest discover -s tests -p "test_*.py" -v
```

### 3. Large-N Streaming FP64 CUDA Suite (Colab A100)

For large-N runs up to $n = 120{,}000, M_w = 30{,}000$ (streaming FP64 CUDA `LinearOperator`, TF32 disabled, peak VRAM `< 13 GB`), see [`colab_gpu_pack/README_COLAB.md`](colab_gpu_pack/README_COLAB.md):

- `colab_gpu_pack/gpu_v7_kernel.py` — Chunked FP64 CUDA V7 & spherical optical lookup kernels
- `colab_gpu_pack/test_gpu_regression.py` — Zero-drift regression gate (`< 1e-13` dense / `< 1e-12` `eigsh`, `0` waist mismatch)
- `colab_gpu_pack/job_apex_a100.py` & `colab_gpu_pack/CausetKernel_A100_Apex_Runner.ipynb` — Pre-registered large-N confirmation suite
- `colab_gpu_pack/import_colab_results.py` — Checksum, finite-value, and transitivity validator for importing Colab results

## Manuscript and arXiv Source

The manuscript source resides in `paper/main.tex` with `paper/references.bib`, `paper/verified_values.tex`, `paper/v2_verified_values.tex` (116 programmatically generated pure-ASCII macros), `paper/tables/*.tex`, and `paper/figures/*.pdf`. Run `scripts/v2_verify_manuscript.py` for static LaTeX, macro, citation, and pure-ASCII verification, and `scripts/v2_pack_overleaf_arxiv.py` to build `v2_outputs/CausetKernel_v2_Overleaf_arXiv.zip`.

## Citation

Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff) and [`.zenodo.json`](.zenodo.json).

```bibtex
@software{liang2027causetkernel,
  author    = {Liang, Chenxu},
  title     = {CausetKernel: Coordinate-Free Electric Weyl Tidal Spectroscopy and Discrete Petrov Classification in Four-Dimensional Causal Sets},
  version   = {2.0.0},
  year      = {2027},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25864220},
  url       = {https://doi.org/10.5281/zenodo.25864220}
}
```

## License

Released under the MIT License; see [LICENSE](LICENSE).
