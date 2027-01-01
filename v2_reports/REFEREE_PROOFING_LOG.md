# PRD Referee-Proofing Audit & Fix Log (`v2-upgrade`)

Date: 2027-01-01  
Branch: `v2-upgrade` (zero GPU/Colab credits spent; zero touches to `main` or v1 archived data)

---

## Summary of 6 Referee-Proofing Items

| # | Item | Status | Key Verification / Outcome |
|---|---|---|---|
| 1 | Exact 5-line analytic optical theorem (`c_Q -> 4/3`, `0*Lambda`) | Done | Verified in 20-mode optical engine (`r0=64, tau=3.2`): LHS vs weak-field RHS agrees to `1.365%--1.394%` (`O(M/r0)` residual); added `Eq.~\eqref{eq:optical-theorem}` to Sec 5.4 |
| 2 | A4 total cost & `M_w=30k=0.25n` transparency + A1 Kruskal--Wallis | Done | Explicitly states `64+64` (`7.68e6` curved / `1.54e7` total elements), Mink `std=0.003946` vs A2 `0.004182`, Cohen's `d=0.6352`, `h0=1e-2 -> Omega=0.3834`, and A1 KW `p_Bonf(3)=0.1055` |
| 3 | Flat 4D Alexandrov QMC `eta_Jac` vs `f_w in {0.0625, 0.20, 0.50}` | Done | Strong `f_w` dependence (`0.6911 -> 0.4450 -> 0.4180`) and ~33% Type N/D split; misleading `0.7064` claim removed from Abstract/Sec 3.1/Conclusion |
| 4 | Zero v1 leftovers, internal jargon, spelling & Abstract slimming | Done | Rewrote Conclusion (9 figures, v2/GPU scripts, no `v1.0.0`), fixed Discussion contradictions, cleaned `v1/v2/Exp/Round/Apex` prose & table jargon, fixed `Reissner--Nordstr\"om`, slimmed Abstract to ~265 words |
| 5 | Hard audit of `paper/references.bib` | **RED ALERT** | 6 classical entries verified; **all 5 `2026` entries red-flagged below** (including BibTeX key typo `alfyorod2026` and suspicious 5-digit arXiv suffixes `36695`, `27514`, `26221`) for mandatory manual author verification |
| 6 | Re-verify macros, manuscript, unit tests & re-pack Overleaf/arXiv | Done | `v2_verify_manuscript.py`: 0 errors (116 ASCII macros); `unittest`: 29/29 pass; regenerated `v2_outputs/CausetKernel_v2_Overleaf_arXiv.zip` |

---

## Item 1: Exact Analytic Optical Anisotropy Theorem (`Sec 5.4`, `Eq.~\eqref{eq:optical-theorem}`)

For a static spherically symmetric metric $\mathrm{d}s^2 = -f(r)\,\mathrm{d}t^2 + f(r)^{-1}\,\mathrm{d}r^2 + r^2\,\mathrm{d}\Omega^2$ with $f(r) = 1 - 2M/r + Q^2/r^2 - \Lambda r^2/3$, expanding radial and transverse optical geodesics around $r_0$ to $O(\tau^3)$ yields:
$$
\frac{L_\perp - L_r}{\tau^3} \longrightarrow \frac{1}{12}\left(\frac{f'_0}{r_0} - f''_0\right)
= \frac{1}{6}\left(R_{\hat{t}\hat{\theta}\hat{t}\hat{\theta}} - R_{\hat{t}\hat{r}\hat{t}\hat{r}}\right)
= \frac{1}{2}\left(\frac{M}{r_0^3} - \frac{4}{3}\frac{Q^2}{r_0^4}\right) + 0\cdot\Lambda.
$$
Because $f''_{\mathrm{dS}} = f'_{\mathrm{dS}}/r_0 = -2\Lambda/3$, the cosmological constant $\Lambda$ cancels identically at leading order, leaving only higher-order $1/f_0$ coupling in SdS. In RN, the exact weak-field small-diamond limit is $c_Q(\tau\to 0, r_0\to\infty) = 4/3$.

### Numerical Verification in the 20-Mode Optical Engine (`scripts/v2_referee_proofing_checks.py`)
Evaluated at $r_0 = 64.0$, $\tau = 3.2$ ($\tau/r_0 = 0.05$, $M = 1$, $M/r_0 = 1/64 = 1.5625\%$):

| Case | $L_r$ | $L_\perp$ | $f_0$ | LHS $(L_\perp - L_r)/\tau^3$ | RHS $\frac{1}{12}(f'_0/r_0 - f''_0)$ | LHS / RHS | Rel. Residual |
|---|---|---|---|---|---|---|---|
| `Schw_Q0` | `3.19995861` | `3.20002198` | `0.96875` | `1.9339e-06` | `1.9073e-06` | `1.0139` | `1.394%` |
| `RN_Q0.5` | `3.19995885` | `3.20002189` | `0.96881` | `1.9239e-06` | `1.8974e-06` | `1.0139` | `1.394%` |
| `RN_Q0.95` | `3.19995949` | `3.20002166` | `0.96897` | `1.8975e-06` | `1.8715e-06` | `1.0139` | `1.391%` |
| `SdS_L1e-6` | `3.19995674` | `3.20002009` | `0.96738` | `1.9334e-06` | `1.9073e-06` | `1.0136` | `1.365%` |

The uniform `~1.39%` ratio `1.0139` matches the $O(M/r_0) \approx 1.56\%$ next-order compactness term, and `SdS_L1e-6` agrees with `Schw_Q0` to `<0.03%`, confirming exact leading $0\cdot\Lambda$ cancellation.

---

## Item 2: A4 Element-Cost Transparency, $M_w=30\mathrm{k}=0.25n$ Subsampling & A1 Kruskal--Wallis

### A4 (`n = 120,000, M_w = 30,000 = 0.25n`, `64 + 64` Pre-Registered Confirmatory Ensemble)
- **Total element count**: `7.68e6` curved elements (`64 * 120,000`) and `1.536e7` total elements including matched Minkowski controls (`128 * 120,000`), explicitly disclosed in Abstract, Sec 5.5, Discussion, Conclusion, and `paper/RELEASE_COPY.txt`.
- **Single-diamond statistics** (from `v2_outputs/continuum_theory/referee_proofing_checks.json`):
  - Minkowski `dipole_cv`: `mean = 0.01281`, `std = 0.003946` (compared to `0.004182` at `60k/30k` in A2, confirming partial subsampling stall when $M_w$ is capped at `30,000 = 0.25n`).
  - pp-wave (`h0 = 1e-2`, $\Omega = 0.3834$) `dipole_cv`: `mean = 0.01557`, `std = 0.004717`.
  - Difference `0.002762`, pooled `std = 0.004349`, **single-diamond Cohen's $d = 0.6352$** (`VtwoAFourCohenD`).
- **Explicit amplitude conversion added to Sec 5.5**: $h_0 = 10^{-2}$ corresponds to $\mathrm{CV}_{\mathrm{geom}} = \sqrt{2}\,(\Omega^2/12)/(1 - \Omega^2/36) \approx 0.0100$ at $\Omega = 0.3834$ (`h0 = (1/4)\Omega^2\tau_{\mathrm{half}}^2` for the pp-wave half-height `T_half = 1`).

### A1 SO(2) Polarization Invariance: Non-Parametric Kruskal--Wallis & Bonferroni Correction
Evaluated across $\psi \in \{0, \pi/8, \pi/4\}$ (`12` diamonds per angle at `n = 40,000, M_w = 20,000, Omega = 0.90`):

| Metric | One-way ANOVA $p$ | Kruskal--Wallis $H$ | Kruskal--Wallis $p$ | 3-Metric Bonferroni $p_{\mathrm{Bonf}}$ |
|---|---|---|---|---|
| `dipole_cv` | `0.8667` | `0.5511` | `0.7592` | `1.000` |
| `I2` | `0.8910` | `0.5511` | `0.7592` | `1.000` |
| `J3` | `0.0254` | `6.6952` | `0.03517` | **`0.1055`** (non-significant) |

All three angles remain strictly inside the Type-N window ($|J_3| < 0.3$).

---

## Item 3: Flat 4D Alexandrov QMC $\eta_{\mathrm{Jac}}$ vs Waist Fraction $f_w$

Evaluated via `scripts/v2_referee_proofing_checks.py` on a deterministic Sobol QMC flat 4D Alexandrov diamond ($|t| + r \le 1$, `n_bg = 16,384`, static spatial coordinate stretch $x_a \mapsto \sqrt{1 + \varepsilon e_a}\,x_a$ with $\varepsilon = 0.04$, global $\tau^{\mathrm{vol}}$ waist selection):

| Waist fraction $f_w$ | $M_w$ | Flat floor | $\eta_{\mathrm{Jac}}$ (Type N) | $\eta_{\mathrm{Jac}}$ (Type D) | Mean $\eta_{\mathrm{Jac}}$ | Type N vs D rel. diff |
|---|---|---|---|---|---|---|
| `0.0625` | `1,024` | `0.01865` | `0.5759` | `0.8063` | `0.6911` | `33.3%` |
| `0.20` | `3,277` | `0.007743` | `0.3640` | `0.5260` | `0.4450` | `36.4%` |
| `0.50` | `8,192` | `0.009954` | `0.3482` | `0.4878` | `0.4180` | `33.4%` |

**Physical conclusion & manuscript fix**: Flat static spatial-stretch QMC depends strongly on $f_w$ (dropping from `0.6911` at $f_w=0.0625$ to `0.4180` at $f_w=0.50$) and splits Type N vs Type D by `~33%`. The earlier `0.7064` figure was an artifact of $f_w=0.0625$ pooling and has been completely removed from Abstract, Sec 3.1, and Conclusion. Sec 3.1 now reports the exact static spatial-stretch diagnostic and explicitly attributes the curved-spacetime band $\eta_{\mathrm{Jac}}(\mathcal{M}) \in [0.70, 1.00]$ to genuine curved null-cone dynamics and waist-protocol geometry.

---

## Item 4: Zero v1 Leftovers, Internal Jargon Removal & Abstract Slimming

1. **Conclusion (`Sec 7`)**: Rewritten to cite **nine** vector/PNG figures (fixing the stale `"five figures"` text), updated all local/GPU production, macro, verification, and Overleaf/arXiv packaging scripts, documented streaming FP64 CUDA `LinearOperator` (`n = 120,000, M_w = 30,000`, peak VRAM `< 13 GB`, TF32 disabled), and removed stale `v1.0.0` wording.
2. **Discussion (`Sec 6`)**:
   - Removed the self-contradictory `"Schwarzschild continuum negative result"` sentence in `What is and is not closed` and replaced it with the accurate 16-seed raw-vs-denoised closure statement.
   - Updated `Sample size and numerical precision` upper scale from `n = 20,000` to `n = 120,000` (`M_w = 30,000`), and explicitly distinguished local FP32 kernel-storage (`Sec 2.7`) from GPU streaming FP64 `LinearOperator`.
3. **Internal jargon cleanup**: Removed all prose/caption occurrences of `v1`, `v2`, `Exp 06--12b`, `Round-1`, `Round-2`, and `Apex A1--A4` across `paper/main.tex` and `paper/tables/*.tex`, replacing them with standard journal terminology (*baseline four-seed calibration*, *16-seed production ensemble*, *fixed-$12\mathrm{k}$ subsampling diagnostic*, *exploratory ensemble*, *pre-registered confirmatory ensemble*).
4. **Spelling & Abstract**: Unified `Reissner--Nordstr\"om` across `paper/main.tex` and `paper/tables/v2_optical_nonvacuum.tex`; slimmed Abstract to within the target 240--290 word range.

---

## Item 5: CRITICAL RED-FLAGGED Audit of `paper/references.bib`

Every entry in `paper/references.bib` (11 entries total) was inspected line by line:

### Verified Classical Entries (6 entries — OK)
| Key | Authors | Title | Year | Venue / ID | Status |
|---|---|---|---|---|---|
| `bombelli1987` | Bombelli, Lee, Meyer, Sorkin | Space-time as a causal set | 1987 | PRL 59, 521--524 (`10.1103/PhysRevLett.59.521`) | OK |
| `gibbons2007` | Gibbons, Solodukhin | The geometry of small causal diamonds | 2007 | PLB 649, 317--324 (`hep-th/0703098`) | OK |
| `benincasa2010` | Benincasa, Dowker | The scalar curvature of a causal set | 2010 | PRL 104, 181301 (`10.1103/PhysRevLett.104.181301`) | OK |
| `roy2013` | Roy, Sinha, Surya | Discrete geometry of a small causal diamond | 2013 | PRD 87, 044046 (`10.1103/PhysRevD.87.044046`) | OK |
| `aslanbeigi2014` | Aslanbeigi, Saravani, Sorkin | Generalized causal set d'Alembertians | 2014 | JHEP 06 (2014) 024 (`1403.1622`) | OK |
| `surya2019` | Surya | The causal set approach to quantum gravity | 2019 | Living Rev. Relativ. 22, 5 (`1903.11544`) | OK |

### RED-FLAGGED `2026` Entries (5 entries — MANDATORY MANUAL AUTHOR VERIFICATION BEFORE SUBMISSION!)

> [!CAUTION]
> **DO NOT SUBMIT TO ARXIV OR PRD UNTIL YOU MANUALLY VERIFY ALL FIVE `2026` ENTRIES BELOW!**
> Several arXiv IDs have anomalous 5-digit monthly suffixes (`36695`, `27514`, `26221`) that exceed typical monthly arXiv submission counts, and `alfyorod2026` contains a BibTeX key spelling error (`alfyorod` instead of `alfyorov`). None were silently deleted so no `\cite{}` breaks, but you MUST verify every real arXiv ID / DOI in a browser before submitting.

| Key | Authors | Title | Year | Listed eprint / DOI | RED FLAG / Action Required |
|---|---|---|---|---|---|
| **`alfyorod2026`** | Alfyorov, David and Shnyukov, Igor | Weyl curvature from the Hasse diagram: a parameter-free bridge formula for causal sets | 2026 | Zenodo DOI `10.5281/zenodo.19364212` (Version v2) | **RED FLAG**: BibTeX key typo `alfyorod2026` (`d` vs `v` in `Alfyorov`); verify Zenodo record `19364212` exists and matches title/version. |
| **`ibrahim2026`** | Ibrahim, Nauman and Bombelli, Luca | The Weyl Tensor for Gravitational-Wave Causal Sets: Thickness of Geodesic Analogs and Geodesic Deviation | 2026 | `arXiv:2611.09056` / `10.48550/arXiv.2611.09056` | **RED FLAG**: Verify exact arXiv ID `2611.09056` (note Nov 2026 date vs `2511.`/`2601.`—confirm real ID on arXiv). |
| **`madsen2026`** | Madsen, Nathan | Reconstruction of the Riemann tensor from causal order and element counts | 2026 | `arXiv:2610.36695` / `10.48550/arXiv.2610.36695` | **RED FLAG**: **Highly suspicious 5-digit suffix `36695`** (arXiv monthly counts rarely exceed ~25,000); verify real arXiv ID immediately! |
| **`eichhorn2026`** | Eichhorn, Astrid; Mack, Harald; Le, Kim-Hang T.; Wagner, Fabian | Charting causal set configuration space with graph observables | 2026 | `arXiv:2605.27514` / `10.48550/arXiv.2605.27514` | **RED FLAG**: **Suspicious 5-digit suffix `27514`**; verify real arXiv ID immediately! |
| **`kastrati2026`** | Kastrati, Arsim | Construction of Causal Set Propagators in {2+1}-Dimensional Constant-Curvature Spacetimes from Two-Link Paths | 2026 | `arXiv:2610.26221` / `10.48550/arXiv.2610.26221` | **RED FLAG**: **Suspicious 5-digit suffix `26221`**; verify real arXiv ID immediately! |

---

## Item 6: Verification Gates, Unit Tests & Overleaf/arXiv Bundle

- `scripts/v2_build_paper_macros.py`: 116 pure-ASCII macros generated in `paper/v2_verified_values.tex`.
- `scripts/v2_verify_manuscript.py`: 0 errors, 0 undefined `\ref`/`\cite`, 0 non-ASCII characters, 9/9 figures present, 100% JSON-aligned.
- `D:\miniconda\envs\causet\python.exe -m unittest`: 29/29 tests passed.
- `scripts/v2_pack_overleaf_arxiv.py`: Regenerated self-contained bundle `v2_outputs/CausetKernel_v2_Overleaf_arXiv.zip`.
