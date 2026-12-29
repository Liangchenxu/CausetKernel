# CausetKernel

CausetKernel is a reproducible research repository for coordinate-free curvature, electric-Weyl tidal spectroscopy, and discrete Petrov classification in four-dimensional causal sets. The central operator reads only the Boolean causal matrix \(D\), constructs a permutation-invariant light-cone union-Jaccard kernel, removes the low-order time/radius parity subspace, and extracts a three-dimensional spectral signature in double precision.

Version: v1.0.0  
Author: Chenxu Liang (Independent Researcher)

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
| Wide finite-n Delta_I2 exponent, 95% CI | 1.605 [0.4033, 4.209] | Exp 12b |
| pp-wave boost Doppler log slope | 2.025 (theory 2), R² 0.9829 | Exp 12 |
| Conformal orthogonal decoding | R²(alpha)=0.9020, R²(Omega_W)=0.7441 | Exp 12 |
| pp-wave versus Kasner D, V7 blind accuracy | 91.67% | Exp 12 |
| Minkowski versus Schwarzschild, V7 blind accuracy | 75.00% | Exp 12 |

The results include negative and limiting findings. The unified coordinate-free continuum kernel does not support a universal constant eta_Jac or an origin-forced M/r³ law at finite background. The finite-n wide-range Schwarzschild confidence intervals are too broad to establish an exact r⁻³ exponent. The detailed tables, statistics, runtimes, and physical diagnostics are maintained in the experiment reports under reports/.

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

All quantitative macros and table rows are generated from the finalized results/**/summary.json files by scripts/verify_paper_numbers.py. The current verification report is reports/paper_verification_report.md and covers 117 numeric macros plus braces, environments, citations, labels, cross-references, and figure paths.

The current execution environment has no pdflatex, xelatex, latexmk, bibtex, or tectonic. Therefore paper/main.pdf is not present and no PDF compilation status is claimed. The source bundle can be compiled in Overleaf or in a local TeX installation with:

    pdflatex -interaction=nonstopmode main
    bibtex main
    pdflatex -interaction=nonstopmode main
    pdflatex -interaction=nonstopmode main

## Reproduce

Run from D:\CausetKernel in PowerShell. The full Exp 12b run with restored 20x64 Schwarzschild calculations takes about 45 minutes on the recorded GPU and keeps per-sample checkpoints until final finite-value validation:

    $env:PYTHONPATH = "D:\CausetKernel"
    & "D:\miniconda\envs\causet\python.exe" -u experiments\exp12b_closure_audit.py
    & "D:\miniconda\envs\causet\python.exe" -u scripts\generate_reports.py --experiment exp12b
    & "D:\miniconda\envs\causet\python.exe" -u scripts\make_paper_figures.py
    & "D:\miniconda\envs\causet\python.exe" -u scripts\verify_paper_numbers.py --refresh
    & "D:\miniconda\envs\causet\python.exe" -u scripts\build_arxiv_bundle.py
    & "D:\miniconda\envs\causet\python.exe" -m unittest discover -s tests -p "test_*.py" -v

Install the recorded environment with:

    & "D:\miniconda\envs\causet\python.exe" -m pip install -r requirements.txt

For a CUDA build of PyTorch matching the recorded environment, install PyTorch 2.14.1 from the CUDA 12.6 wheel index before installing the remaining requirements.

The repository separates results/, reports/, paper/, and scripts/. Each experiment writes a finalized summary.json; reports and paper figures are downstream consumers of those files. Coordinates are used only for post-hoc eigenvector audits and never enter a feature extractor.

## Citation

    @software{liang2026causetkernel,
      author  = {Liang, Chenxu},
      title   = {CausetKernel: Coordinate-Free Electric Weyl Tidal Spectroscopy and Discrete Petrov Classification in Four-Dimensional Causal Sets},
      version = {1.0.0},
      year    = {2026},
      note    = {Independent Researcher},
      url     = {https://github.com/Liangchenxu/CausetKernel}
    }

Machine-readable citation metadata is provided by CITATION.cff and .zenodo.json.

## License

The repository is released under the MIT License; see LICENSE.
