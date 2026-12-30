# CausetKernel

[![Preprint DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25783104.svg)](https://doi.org/10.5281/zenodo.25783104)
[![Code DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25782991.svg)](https://doi.org/10.5281/zenodo.25782991)

CausetKernel is a reproducible research repository for coordinate-free curvature, electric-Weyl tidal spectroscopy, and discrete Petrov classification in four-dimensional causal sets. The central operator reads only the Boolean causal matrix \(D\), constructs a permutation-invariant light-cone union-Jaccard kernel, removes the low-order time/radius parity subspace, and extracts a three-dimensional spectral signature in double precision.

Version: v1.0.0  
Author: Chenxu Liang (Independent Researcher), ORCID: 0009-0001-6645-8829

## Core findings

| Result | Finalized value | Source |
|---|---:|---|
| Independent Binet BVP maximum relative error | 4.103e-16 | Exp 12 |
| Maximum transitivity violations in audited curved families | 0 | Exp 12 |
| Minkowski Myrheim-Meyer dimension gate | 3.994 +/- 0.02028 | Exp 12 |
| Old scalar-axis collapse, origin R² | 0.8323 | Exp 11 |
| RNC geometric-axis collapse, origin R² | 0.9846 | Exp 11 |
| Geometric-axis slope eta_Jac | 0.9069 | Exp 11 |
| Kasner Type N versus Type D blind accuracy | 96.88% | Exp 12 |
| Kasner Type I(u=4) versus Type D blind accuracy | 81.25% | Exp 12 |
| Unified Nariai continuum dipole CV | 0.1819 +/- 0.001811 | Exp 12b |
| Task 1 Minkowski continuum dipole floor | 0.009136 +/- 0.002998 | Exp 12b |
| Task 2A M=0 continuum dipole floor (4 seeds, M_w=4000) | 0.009322 +/- 0.001285 | Exp 12b |
| Task 2A Safe retained 5-point raw fit | p=1.03 [0.4247, 1.568], R^2=0.7230 | Exp 12b |
| Task 2A Safe retained denoised Delta_I2 fit | p=1.819 [0.8403, 2.965], R^2=0.7970 | Exp 12b |
| Task 2A Strong 5-point raw fit | p=2.543 [1.531, 3.297], R^2=0.9217 | Exp 12b |
| Task 2A Strong amplitude-denoised fit | p=2.825 [1.584, 3.756], R^2=0.9241 | Exp 12b |
| Task 2A Strong Delta_I2 fit | p=2.715 [1.468, 3.566], R^2=0.9118 | Exp 12b |
| Waist-clock ablation, pp-wave/Mink SNR (chain/volume) | 4.033 / 4.006 | Exp 12b |
| Basis ablation, Kasner-D v4>v3 (without/with u_rad) | 100% / 0% | Exp 12b |
| Bombelli weak-wave V7 budget (h0=0.01, SNR=3) | 2.235e6 single; 1.883e6 for K=8 | Exp 12b |
| Wide finite-n Delta_I2 exponent, 95% CI | 1.605 [0.4033, 4.209] | Exp 12b |
| pp-wave boost Doppler log slope | 2.025 (theory 2), R² 0.9829 | Exp 12 |
| Conformal orthogonal decoding | R²(alpha)=0.9020, R²(Omega_W)=0.7441 | Exp 12 |
| pp-wave versus Kasner D, V7 blind accuracy | 91.67% | Exp 12 |
| Minkowski versus Schwarzschild, V7 blind accuracy | 75.00% | Exp 12 |

The results include negative and limiting findings. The first-order RNC relation is written as Delta_Weyl ~ eta_Jac(M) CV_geom, with global fit eta_Jac=0.9069 and R^2=0.9846; the continuum audit resolves a mild spacetime dependence, so eta_Jac(M) is not a strict universal scalar. The four-seed Strong Schwarzschild protocol uses five radii and four M=0 controls. Raw, amplitude-denoised, and unbiased-I2 exponents all have 95% intervals covering three, but the intervals remain wide enough that the continuum audit is compatibility evidence rather than a precision measurement. All points, including those below SNR=2, remain in the report tables. The detailed statistics, runtimes, and physical diagnostics are maintained under reports/.

## Publication figures

All five figures are generated directly from finalized JSON by scripts/make_paper_figures.py.

### Figure 1: Waist-ellipsoid collapse

[![Figure 1 preview](paper/figures/fig1_waist_ellipsoid_collapse.png)](paper/figures/fig1_waist_ellipsoid_collapse.pdf)

### Figure 2: Petrov ladder and cubic invariant

[![Figure 2 preview](paper/figures/fig2_petrov_kasner_j3.png)](paper/figures/fig2_petrov_kasner_j3.pdf)

### Figure 3: Schwarzschild tidal law and axis locking

[![Figure 3 preview](paper/figures/fig3_schwarzschild_tidal_law.png)](paper/figures/fig3_schwarzschild_tidal_law.pdf)

### Figure 4: Boost scaling and conformal decoding

[![Figure 4 preview](paper/figures/fig4_boost_and_conformal_decoding.png)](paper/figures/fig4_boost_and_conformal_decoding.pdf)

### Figure 5: Baselines and waist ablation

[![Figure 5 preview](paper/figures/fig5_baselines_and_ablation.png)](paper/figures/fig5_baselines_and_ablation.pdf)

## Manuscript

The manuscript source is paper/main.tex with bibliography paper/references.bib and generated numeric macros paper/verified_values.tex. The arXiv/Overleaf source bundle is paper/arxiv_submission.tar.gz.

All quantitative macros and table rows are generated from the finalized results/**/summary.json files by scripts/verify_paper_numbers.py. The current verification report is reports/paper_verification_report.md and covers generated numeric macros and table rows plus pure-ASCII, wide-table, BibTeX, path-compliance, brace, environment, citation, label, cross-reference, and figure checks.

The current execution environment has no pdflatex, xelatex, latexmk, bibtex, or tectonic. Therefore paper/main.pdf is not present and no PDF compilation status is claimed. The source bundle can be compiled in Overleaf or in a local TeX installation with:

    pdflatex -interaction=nonstopmode main
    bibtex main
    pdflatex -interaction=nonstopmode main
    pdflatex -interaction=nonstopmode main

## Reproduce

Run from the repository root in PowerShell. Replace <causet-python> with the path to the prepared Python interpreter. The full Exp 12b run with restored 20x64 Schwarzschild calculations takes about an hour on the recorded GPU and keeps per-sample checkpoints until final finite-value validation:

    $env:PYTHONPATH = (Get-Location).Path
    & "<causet-python>" -u experiments\exp12b_closure_audit.py
    & "<causet-python>" -u scripts\exp12b_referee_extensions.py
    & "<causet-python>" -u scripts\generate_reports.py --experiment exp12b
    & "<causet-python>" -u scripts\make_paper_figures.py
    & "<causet-python>" -u scripts\verify_paper_numbers.py --refresh
    & "<causet-python>" -u scripts\build_arxiv_bundle.py
    & "<causet-python>" -m unittest discover -s tests -p "test_*.py" -v

Install the recorded environment with:

    & "<causet-python>" -m pip install -r requirements.txt

For a CUDA build of PyTorch matching the recorded environment, install PyTorch 2.14.1 from the CUDA 12.6 wheel index before installing the remaining requirements.

The repository separates results/, reports/, paper/, and scripts/. Each experiment writes a finalized summary.json; reports and paper figures are downstream consumers of those files. Coordinates are used only for post-hoc eigenvector audits and never enter a feature extractor.

## Citation

### BibTeX

    @software{liang2026causetkernel,
      author    = {Liang, Chenxu},
      title     = {CausetKernel: Coordinate-Free Electric Weyl Tidal Spectroscopy and Discrete Petrov Classification in Four-Dimensional Causal Sets},
      version   = {1.0.0},
      year      = {2026},
      publisher = {Zenodo},
      doi       = {10.5281/zenodo.25782991},
      url       = {https://doi.org/10.5281/zenodo.25782991}
    }

    @misc{liang2026preprint,
      author    = {Liang, Chenxu},
      title     = {Coordinate-Free Electric Weyl Tidal Spectroscopy and Discrete Petrov Classification in Four-Dimensional Causal Sets},
      year      = {2026},
      publisher = {Zenodo},
      doi       = {10.5281/zenodo.25783104},
      url       = {https://doi.org/10.5281/zenodo.25783104}
    }

### APA (7th edition)

    Liang, C. (2026). CausetKernel: Coordinate-Free Electric Weyl Tidal Spectroscopy and Discrete Petrov Classification in Four-Dimensional Causal Sets (Version 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25782991

    Liang, C. (2026). Coordinate-Free Electric Weyl Tidal Spectroscopy and Discrete Petrov Classification in Four-Dimensional Causal Sets [Preprint]. Zenodo. https://doi.org/10.5281/zenodo.25783104

Machine-readable citation metadata is provided by CITATION.cff and .zenodo.json.

## License

The repository is released under the MIT License; see LICENSE.
