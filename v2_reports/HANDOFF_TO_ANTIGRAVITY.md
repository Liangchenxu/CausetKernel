# CausetKernel v2.0 Handoff to Antigravity

Updated: 2026-12-30

Branch: `v2-upgrade`

Baseline `main` (must remain unchanged): `ab28873e58f9999bf385e05f6af87c503f8b55a5`

## 1. Commit and workspace state

| Milestone | Commit |
|---|---|
| Task 2.1 V7 acceleration + checkpointed Schwarzschild | `3b286eb44524d27fa5199f7770a56ad8dfc0d108` |
| Task 2.2 mixed curvature + weak wave | `903b25e1fb746af1e0fb8874d66edc62ed439f9a` |
| Task 2.2b source audit + corrected budgets + production interfaces | `4c25a5cbcf123d217c5d4eaf910ee1b5e076d376` |
| Task 2.2c handoff | Current `HEAD` containing this file (immediate child of `4c25a5c`); confirm with `git rev-parse HEAD` |

Hard workspace rules:

- Do not modify `main`, archived v1 commits, v1 result directories, or `v2_outputs/schwarzschild_continuum/`.
- `v2_outputs/` is local and ignored; never commit raw checkpoints or caches.
- Use `D:\miniconda\envs\causet\python.exe -u` and PowerShell syntax on this machine.
- Run tests with `python -m unittest`, not `pytest`.
- Any figure or table builder must explicitly emit `PENDING` when its production JSON is missing; never synthesize placeholder measurements.

## 2. Scoped Task 2.2c outcome

Completed and verified in this branch state:

1. The v1/v2 weak-wave baseline discrepancy was traced to fitting inputs, not to the budget formula.
2. Production RN analysis now evaluates all three physical scalings in parallel: `c_Q=1.0`, optical `c_Q=1.296`, and full-Riemann `c_Q=4/3`.
3. Publication figures and embeddable LaTeX tables were generated from finalized JSON.
4. A resumable one-command production queue and this handoff manual were added.

Task 2.2c did not start production work. No production claim below is inferred from pilot or smoke data.

## 3. Delivered file manifest

### Source, scripts, and tests

- `src/v2_weyl_probes.py`
- `src/v2_spherical_metrics.py`
- `src/v2_mixed_curvature.py`
- `scripts/v2_v7_profile.py`
- `scripts/v2_v7_regression.py`
- `scripts/v2_render_reports.py`
- `scripts/v2_schwarzschild_continuum.py`
- `scripts/v2_schwarzschild_summary.py`
- `scripts/v2_mixed_curvature_audit.py`
- `scripts/v2_weak_wave_variance.py`
- `scripts/v2_render_step2_report.py`
- `scripts/v2_make_figures_and_tables.py`
- `scripts/v2_run_prod_queue.ps1`
- `tests/test_v2_weyl_probes.py`
- `tests/test_v2_mixed_curvature.py`

### Reports, figures, and tables

- `v2_reports/step1_bench.md`
- `v2_reports/step1_accel_and_schwarzschild.md`
- `v2_reports/step2_mixed_curvature_and_weak_wave.md`
- `v2_reports/step2b_code_audit.md`
- `v2_reports/V2_PROGRESS.md`
- `v2_reports/HANDOFF_TO_ANTIGRAVITY.md`
- `v2_reports/figures/fig_v2_optical_nonvacuum.pdf`
- `v2_reports/figures/fig_v2_optical_nonvacuum.png`
- `v2_reports/figures/fig_v2_weak_wave_closure.pdf`
- `v2_reports/figures/fig_v2_weak_wave_closure.png`
- `v2_reports/figures/fig_v2_schwarzschild_16seed.pdf`
- `v2_reports/figures/fig_v2_schwarzschild_16seed.png`
- `v2_reports/tables/v2_optical_nonvacuum.tex`
- `v2_reports/tables/v2_weak_wave_budget.tex`
- `v2_reports/tables/v2_schwarzschild_seed_comparison.tex`

FIG files are regenerated from these local JSON inputs:

- `v2_outputs/mixed_curvature_prod/optical_check.json`
- `v2_outputs/weak_wave_v2/summary.json`
- `v2_outputs/schwarzschild_continuum/summary.json`

The last input is read-only and owned by the background Schwarzschild campaign.

## 4. Verified conclusions vs pending items

### Verified hard results

| Item | Verified result |
|---|---|
| V7 acceleration | 1.815x single-sample median and 1.493x full pipeline; v1/v2 maximum relative error 0 |
| Numerical regression | Waist mismatch 0, curved transitivity violations 0, threshold `<1e-13` passed |
| Independent Schwarzschild audit | Frozen Binet BVP maximum relative error `4.103e-16` |
| Exact diamond boundary | Exp 12b Task 2A has 0 boundary violations |
| SdS deterministic optical scan | Fixed `M=1`, `cv_geom_opt` drifts up to 2.46% at `r0=3.2` and 1.61% at `r0=4.0` |
| RN deterministic optical scan | Best effective coefficient `c_Q=1.2961024552244196`, `R^2=0.999885`, between 1 and 4/3 |
| Non-vacuum Binet audit | SdS `1.821e-15`; RN `1.318e-15` in pilot; production smoke `9.808e-16` and `1.330e-15` |
| Non-vacuum transitivity | SdS and RN causal matrices both have 0 violations |
| Weak-wave model closure | Measured vs orthogonal prediction: `z=-0.1275` at `omega=0.35`, `z=0.2776` at `omega=0.50` |
| Honest budgets B/C | `B`: single `2.494e5`, K=8 total `6.279e5`; `C`: single `2.087e5`, K=8 total `5.669e5` |
| Deprecated naive budget | K=8 `8.978e4` is explicitly marked `DEPRECATED_OVER_OPTIMISTIC` |
| v1 baseline discrepancy | Formula, `eta_Jac`, `h0`, target SNR and `K` match; difference comes from 10 heterogeneous v1 points including `n=20000` vs four n levels with 24 fresh Mink samples each |
| 16-seed Schwarzschild continuum | Complete `16/16` (`complete_for_target=true`); v2 `p_cont`: raw `2.444 [1.977, 2.772]`, amplitude-denoised `2.884 [2.152, 3.452]`, `Delta_I2` `2.848 [2.132, 3.402]`; width ratios vs v1 `0.4502 / 0.5984 / 0.6052` |
| Unit tests | 29 tests passed via `unittest` |

The v1/v2 weak-wave comparison is recorded line by line in `v2_reports/step2b_code_audit.md` Section 6 and summarized in `v2_reports/step2_mixed_curvature_and_weak_wave.md` Section 4.

Pilot mixed-curvature data are underpowered and must not be presented as a detection: 3-seed SdS `Delta_Weyl` spread is `1.577`; RN pilot correlation with Weyl amplitude is `r=-0.0334`, `R^2=0.00111`.

### Pending production results (do not claim complete)

| Pending item | Current state | Required closure |
|---|---|---|
| 24-diamond `omega=0.50` weak-wave detection | Only 2-diamond checkpoint smoke exists | Run queue target `v2_outputs/weak_wave_detect/` to 24/24 diamonds; only then report SNR/3sigma |
| 8-seed SdS/RN production | `v2_outputs/mixed_curvature_prod/summary.json` absent; report explicitly prints `PENDING` | Run the queue production stage and inspect the 8-seed aggregate |
| Paper synchronization | `paper/main.tex` still contains v1 four-seed and old weak-wave claims; Schwarzschild 16-seed JSON is now finalized | Update Schwarzschild rows immediately, and update weak-wave/non-vacuum claims only after their production inputs are finalized |

## 5. Production queue

The 16-seed Schwarzschild job has completed, so the queue is ready to run:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\v2_run_prod_queue.ps1
```

The queue stops on the first nonzero exit code and executes, in order:

```powershell
$env:PYTHONPATH = (Get-Location).Path
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_weak_wave_variance.py --detect-omega 0.50 --n-diamonds 24 --output-dir v2_outputs\weak_wave_detect
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_mixed_curvature_audit.py --preset production --n-seeds 8 --n-bg 10000 --m-w 2000
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_render_step2_report.py
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_make_figures_and_tables.py
```

Both long stages support per-item JSON checkpoints and can be resumed by rerunning the same commands. Do not delete checkpoint directories.

## 6. `paper/main.tex` synchronization map

Line numbers are the `rg -n` snapshot from 2026-12-30. Re-run the search before editing because they can shift:

```powershell
rg -n "^\\(section|subsection|paragraph)|\\includegraphics|Schwarzschild wide-range|Weak-wave scaling|Bombelli|continuum|limitations|Kerr|c_Q|SdS|RN" paper/main.tex
```

| Location | What must change after production closure |
|---|---|
| `paper/main.tex:22` Abstract | Replace four-seed Schwarzschild wording with the finalized 16-seed result, explicitly noting raw CI does not cover 3.0 while the denoised intervals do; replace weak-wave single budget only after production closure and correctly label v1 table baseline |
| `paper/main.tex:27-37` Introduction | Lines 31-33 distinguish weak-wave versus strong-curvature regimes; update Bombelli comparison and honest sample demands, and state non-vacuum SdS/RN findings only from production data |
| `paper/main.tex:182-224` Waist geometry and continuum kernel | Lines 211-218 define `eta_Jac(M)` and continuum protocol; add the deterministic SdS Ricci drift and RN `c_Q` mechanism after `c_Q` production test is finalized; Fig. 1 is referenced at lines 220-224 |
| `paper/main.tex:259-283` Optical solver and Binet audit | Add general static spherical SdS/RN solver extension, horizon safety, and independent Binet/transitivity audits |
| `paper/main.tex:374-440` Schwarzschild wide-range closure | Replace four-seed text with finalized 16-seed intervals; state that raw `[1.977, 2.772]` excludes 3.0 while amplitude-denoised and Delta_I2 intervals cover it; reconcile 0.82 radial-lock claim against updated calculations |
| `paper/main.tex:406-411` Fig. 3 block | Current embed is `figures/fig3_schwarzschild_tidal_law.pdf`; substitute/reference the finalized v2 figure only after 16/32 seeds |
| `paper/main.tex:413-437` Schwarzschild tables | Import finalized v2 seed-comparison values from `v2_reports/tables/v2_schwarzschild_seed_comparison.tex` (caption already says 16/16 seeds) |
| `paper/main.tex:530-573` Discussion and Limitations | Line 546-547 is the weak-wave/Bombelli section; 549-550 is continuum limitations; 554-555 is sample size; 572-573 is the scope boundary |
| `paper/main.tex:575-586` Conclusion and Data Availability | Lines 578 summarize weak-wave and four-seed statements; lines 585-586 describe availability. Update with v2 conclusions and clearly state remaining limits |

The Schwarzschild 16/16 JSON is finalized, so `fig_v2_schwarzschild_16seed` and its table can be imported now. Keep the still-pending weak-wave and mixed-curvature outputs explicitly `PENDING` until their production JSON appears.

## 7. v2.0 scope and Paper 2 boundary

- Kerr magnetic Weyl reconstruction is removed from v2.0 and assigned to the separate Paper 2.
- v2.0 focuses on 16-seed Schwarzschild error-bar reduction, the honest weak-wave budget plus an actual 3sigma detection, and the non-vacuum continuous-optical mechanism with production audit.
- `B_ab` reconstruction remains a multi-diamond outlook, not a v2.0 claim.

## 8. Minimal validation before handing back

```powershell
$env:PYTHONPATH = (Get-Location).Path
& "D:\miniconda\envs\causet\python.exe" -m unittest discover -s tests -p "test_*.py" -v
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_make_figures_and_tables.py
git status --short
```

Expected behavior: all tests pass; figure generation is byte-idempotent; if any production JSON is absent, its figure/table remains explicitly `PENDING` rather than fabricated.
