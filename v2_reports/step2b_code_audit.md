# Task 2.2b 源码审计记录（人工逐行复核版）

审计日期：2026-12-30
分支：`v2-upgrade`
基线 commit：`903b25e1fb746af1e0fb8874d66edc62ed439f9a`

本文档在修改 Task 2.2b 核心逻辑之前建立。下面原样摘录现役源码的完整函数或核心区段，并按公式系数、单位、自由度和数据泄露四项逐条自检。

## 1. 通用静态球对称度规、Binet 方程与光学腰围

### 1.1 `f(r)` 与度规导数

来源：`src/v2_spherical_metrics.py`

```python
def metric_f_numpy(
    r: Any, M: float = 1.0, Q: float = 0.0, Lambda: float = 0.0,
) -> np.ndarray:
    ra = np.asarray(r, dtype=np.float64)
    return 1.0 - 2.0 * M / ra + Q * Q / (ra * ra) - Lambda * ra * ra / 3.0


def metric_f_torch(
    r: torch.Tensor, M: torch.Tensor, Q: torch.Tensor, Lambda: torch.Tensor,
) -> torch.Tensor:
    return 1.0 - 2.0 * M / r + Q * Q / (r * r) - Lambda * r * r / 3.0


def _f_derivatives_torch(
    r: torch.Tensor, M: torch.Tensor, Q: torch.Tensor, Lambda: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    inv = 1.0 / r
    inv2 = inv * inv
    inv3 = inv2 * inv
    inv4 = inv2 * inv2
    f = 1.0 - 2.0 * M * inv + Q * Q * inv2 - Lambda * r * r / 3.0
    fp = 2.0 * M * inv2 - 2.0 * Q * Q * inv3 - 2.0 * Lambda * r / 3.0
    fpp = -4.0 * M * inv3 + 6.0 * Q * Q * inv4 - 2.0 * Lambda / 3.0
    return f, fp, fpp
```

逐项审计：

- 系数正确：RN 项为 `Q^2/r^2`，dS 项为 `-Lambda*r^2/3`，对应 `R=4Lambda`。
- 单位一致：`M,r,Q,Lambda^{-1/2}` 的量纲关系在 `f` 中全部消去。
- `f'`、`f''` 与 `f` 逐项一致；`f'>0` 在外部区域不一定处处成立（RN 在大半径处趋近零），代码未假定单调性。
- 离散自由度：SdS 为 `(M,Lambda)`，RN 为 `(M,Q)`，Mink/dS 控制为退化子集，无额外自由拟合参数。

### 1.2 因果菱形光学半径（径向 null wall）

来源：`src/v2_spherical_metrics.py`

```python
def static_spherical_diamond_geometry(
    r0: float, tau_half: float, M: float, Q: float, Lambda: float,
) -> Dict[str, Any]:
    r0 = float(r0)
    f0 = float(metric_f_numpy(r0, M, Q, Lambda))
    if f0 <= 0.0:
        raise ValueError("center is outside the static f>0 region")
    dt = float(tau_half) / math.sqrt(f0)
    r_black, r_cosmo = _horizon_brackets(r0, M, Q, Lambda)
    lo_limit = (
        r_black + min(0.05, max(1.0e-5, 0.05 * (r0 - r_black)))
        if r_black is not None else 1.0e-8
    )
    hi_limit = (r_cosmo - 1.0e-8) if r_cosmo is not None else max(2.0 * r0 + 50.0, r0 + 10.0 * dt)

    def target_minus(r: float) -> float:
        return _tortoise_integral(r0, r, M, Q, Lambda) + dt

    def target_plus(r: float) -> float:
        return _tortoise_integral(r0, r, M, Q, Lambda) - dt

    while target_minus(lo_limit) > 0.0 and r_black is not None:
        lo_limit = r_black + max(1.0e-12, 0.5 * (lo_limit - r_black))
        if lo_limit - r_black < 5.0e-12:
            break
    r_min = brentq(target_minus, lo_limit, r0, xtol=1.0e-13, rtol=1.0e-13)
    hi_probe = hi_limit
    if r_cosmo is not None:
        hi_probe = r_cosmo - 0.25 * (r_cosmo - r0)
    while target_plus(hi_probe) < 0.0:
        if r_cosmo is not None:
            gap = r_cosmo - hi_probe
            if gap <= 1.0e-11:
                raise RuntimeError("could not bracket the outward null wall")
            hi_probe = r_cosmo - 0.5 * gap
        else:
            hi_probe *= 2.0
    r_max = brentq(target_plus, r0, hi_probe, xtol=1.0e-13, rtol=1.0e-13)
    return {
        "r0": r0, "tau_half": float(tau_half), "dt": dt,
        "r_min": float(r_min), "r_max": float(r_max),
        "r_black_horizon": r_black, "r_cosmological_horizon": r_cosmo,
        "f0": f0,
        "half_x": float(max(r0 - r_min, r_max - r0) * 1.02 + 1.0e-6),
        "half_transverse": float(dt * 1.02 + 1.0e-6),
    }
```

审计结论：

- `dt = tau_half/sqrt(f(r0))` 是中心静止观测者的坐标时半宽；`r_* = integral dr/f` 的左右壁满足 `|Delta r_*| = dt`，与静态球对称 null geodesic 一致。
- `r_min`/`r_max` 均限制在 `f>0` 的外区；SdS 同时受黑洞视界与宇宙视界约束，RN 受外视界约束。
- 采样盒 `half_transverse=dt` 是保守上界，因为本任务所有参数满足外部区 `0<f<=1`，光学长度不小于 Euclidean 坐标长度。

### 1.3 独立赤道 Binet 残差与 BVP 积分

来源：`src/v2_spherical_metrics.py`

```python
def _general_binet_full(
    x1: np.ndarray, x2: np.ndarray, M: float, Q: float, Lambda: float,
) -> Tuple[float, float]:
    x1 = np.asarray(x1, dtype=np.float64)
    x2 = np.asarray(x2, dtype=np.float64)
    r1 = float(np.linalg.norm(x1))
    r2 = float(np.linalg.norm(x2))
    cosang = float(np.clip(np.dot(x1, x2) / max(r1 * r2, 1.0e-30), -1.0, 1.0))
    if abs(cosang) >= 1.0 - 1.0e-14:
        return _collinear_optical_distance(r1, r2, M, Q, Lambda), 0.0
    dphi = math.acos(cosang)
    phi = np.linspace(0.0, dphi, 96)
    u0 = 1.0 / r1 + (1.0 / r2 - 1.0 / r1) * phi / dphi
    y0 = np.vstack([
        u0, np.full_like(phi, (1.0 / r2 - 1.0 / r1) / dphi),
    ])

    def fun(_ph: np.ndarray, y: np.ndarray) -> np.ndarray:
        u, up = y
        return np.vstack([
            up,
            -u + 3.0 * M * u * u - 2.0 * Q * Q * u * u * u,
        ])

    def bc(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        return np.array([ya[0] - 1.0 / r1, yb[0] - 1.0 / r2])

    sol = solve_bvp(fun, bc, phi, y0, tol=1.0e-12, max_nodes=20000)
    if not sol.success:
        raise RuntimeError(f"general Binet solve_bvp failed: {sol.message}")
    pd = np.linspace(0.0, dphi, 500)
    ud, upd = sol.sol(pd)
    rd = 1.0 / ud
    fd = metric_f_numpy(rd, M, Q, Lambda)
    first_integral = upd * upd + ud * ud * fd
    fluct = float((first_integral.max() - first_integral.min()) / np.mean(first_integral))

    nodes, weights = np.polynomial.legendre.leggauss(32)
    xs, ws = [], []
    for panel in range(8):
        xs.append((panel + 0.5 * (nodes + 1.0)) / 8.0)
        ws.append(weights / 16.0)
    x = np.concatenate(xs)
    w = np.concatenate(ws)
    ph = x * dphi
    u, up = sol.sol(ph)
    r = 1.0 / u
    f = metric_f_numpy(r, M, Q, Lambda)
    q = up * up + u * u * f
    if np.any(q <= 0.0) or np.any(f <= 0.0) or np.any(u <= 0.0):
        raise RuntimeError("general Binet path reached an invalid region")
    integrand = np.sqrt(q) / (u * u * f)
    distance = float(dphi * np.sum(w * integrand))
    return distance, fluct
```

逐项审计：

- 对 `u=1/r`，(F(u)=u^2 f(1/u)=u^2-2Mu^3+Q^2u^4-\Lambda/3)，(F'(u)/2=u-3Mu^2+2Q^2u^3)，因此 `u''=-F'/2=-u+3Mu^2-2Q^2u^3`，代码残差定义正确；`Lambda` 在形状方程中严格消去，这是预期结果。
- 光学长度 integrand 为 (\sqrt{u'^2+u^2f}/(u^2f))，与 Schwarzschild 旧实现一致。
- 首积分 `up^2+u^2 f` 作为 BVP 独立精度审计，未用生产 20×64 求解器拟合。
- 无隐藏自由度：仅 `(M,Q,Lambda)` 来自物理参数；`tol=1e-12` 是数值求解容差而非统计参数。

### 1.4 精确光学腰围半轴

来源：`src/v2_mixed_curvature.py`（腰围几何实际位于此文件，不在 `v2_spherical_metrics.py`）

```python
def _transverse_proper_length(
    geom: Dict[str, Any], M: float, Q: float, Lambda: float,
) -> float:
    r0 = float(geom["r0"])
    dt = float(geom["dt"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    center = torch.tensor([[r0, 0.0, 0.0]], dtype=torch.float64, device=dev)

    def opt_at(lam: float) -> float:
        endpoint = torch.tensor([[r0, float(lam), 0.0]], dtype=torch.float64, device=dev)
        return float(static_spherical_optical_distance(
            center, endpoint, M=M, Q=Q, Lambda=Lambda, device=str(dev)
        ).item())

    hi = max(dt, 1.0)
    while opt_at(hi) < dt:
        hi *= 2.0
    lam = brentq(lambda x: opt_at(x) - dt, 1.0e-12, hi, xtol=1.0e-13, rtol=1.0e-13)
    endpoint = torch.tensor([[r0, float(lam), 0.0]], dtype=torch.float64, device=dev)
    _energy, c, e2, L_chord, s_nodes, weights, sin_mat, cos_mat, mode_k = (
        _static_spherical_optical_solve_batch(
            center, endpoint,
            torch.tensor([M], dtype=torch.float64, device=dev),
            torch.tensor([Q], dtype=torch.float64, device=dev),
            torch.tensor([Lambda], dtype=torch.float64, device=dev),
        )
    )
    dx = endpoint - center
    E = c @ sin_mat.t()
    Ep = (c * mode_k[None, :]) @ cos_mat.t()
    q = center[:, None, :] + s_nodes[None, :, None] * dx[:, None, :] + (L_chord[:, None] * E)[:, :, None] * e2[:, None, :]
    p = dx[:, None, :] + (L_chord[:, None] * Ep)[:, :, None] * e2[:, None, :]
    r = torch.linalg.vector_norm(q, dim=-1)
    rdot = torch.sum(q * p, dim=-1) / r
    p2 = torch.sum(p * p, dim=-1)
    f = metric_f_torch(
        r,
        torch.tensor([[M]], dtype=torch.float64, device=dev),
        torch.tensor([[Q]], dtype=torch.float64, device=dev),
        torch.tensor([[Lambda]], dtype=torch.float64, device=dev),
    )
    proper_speed = torch.sqrt(torch.clamp_min(rdot * rdot / f + (p2 - rdot * rdot), 0.0))
    return float(torch.sum(weights * proper_speed).item())


def static_spherical_waist_geometry(
    r0: float, tau_half: float, M: float, Q: float, Lambda: float,
) -> Dict[str, Any]:
    geom = static_spherical_diamond_geometry(r0, tau_half, M, Q, Lambda)
    radial = 0.5 * (
        _proper_radial_distance(geom["r_min"], r0, M, Q, Lambda)
        + _proper_radial_distance(r0, geom["r_max"], M, Q, Lambda)
    )
    transverse = _transverse_proper_length(geom, M, Q, Lambda)
    axes = np.array([radial, transverse, transverse], dtype=np.float64)
    axes_sq = axes * axes
    cv_geom = float(np.std(axes_sq) / np.mean(axes_sq))
    weyl_amp = float(M / (r0 ** 3) - (Q * Q) / (r0 ** 4))
    weak_axes_sq = 1.0 + (float(tau_half) ** 2 / 3.0) * np.array(
        [-2.0 * weyl_amp, weyl_amp, weyl_amp], dtype=np.float64
    )
    cv_geom_weyl_weak = float(np.std(weak_axes_sq) / max(np.mean(weak_axes_sq), 1.0e-15))
    return {
        **geom,
        "L_radial": float(radial),
        "L_transverse": float(transverse),
        "cv_geom": cv_geom,
        "cv_geom_weyl_weak": cv_geom_weyl_weak,
        "weyl_amplitude": weyl_amp,
        "ricci_scalar": float(4.0 * Lambda),
        "traceless_ricci_scale": float(Q * Q / (r0 ** 4)),
    }
```

逐项审计：

- 横向端点选为 areal 笛卡尔坐标中的 `(r0, lambda, 0)`，用 20×64 求解器调至与中心光学距离 `dt` 相等；随后沿优化曲线积分空间固有长度 `sqrt(rdot^2/f + (p^2-rdot^2))`，与空间度规 `dr^2/f+r^2 dOmega^2` 一致。
- 径向半轴取内侧与外侧固有径向距离的平均值，与旧 Schwarzschild `L_radial` 半弦定义一致；横向半轴依赖 `(r0,lambda,0)` 这条 areal 坐标构造的协议，严格来说不是坐标无关的 RNC 椭球量，需在报告中明确这一口径。
- `weyl_amp=M/r0^3-Q^2/r0^4` 是 RN/Weil 的 (\Psi_2) 幅值；`cv_geom_weyl_weak` 使用纯 Weyl 弱场轴 `1+(tau^2/3)E`，不包含任何 Ricci/Λ 项。
- `traceless_ricci_scale=Q^2/r0^4` 是现象学尺度代理，不是规范不变 Ricci 范数；只用作回归对照，不应写成完整黎曼不变量。

## 2. `Delta_Weyl`、`eta_Weyl` 与数据控制

来源：`scripts/v2_mixed_curvature_audit.py`（统计派生定义位于审计脚本；`src/v2_mixed_curvature.py` 仅提供原语）

```python
dip_obs = float(obs["dipole_cv"][0])
dip_flat = float(flat["dipole_cv"][0])
delta_dip = math.sqrt(max(0.0, dip_obs * dip_obs - dip_flat * dip_flat))
i2_obs = [rec["features"]["I2"] for rec in obs_recs]
i2_flat = [rec["features"]["I2"] for rec in flat_recs]
i3_obs = [rec["features"]["I3"] for rec in obs_recs]
i3_flat = [rec["features"]["I3"] for rec in flat_recs]
i2_diff = _bootstrap_mean_diff(i2_obs, i2_flat, 250000 + ci, 2000)
i3_diff = _bootstrap_mean_diff(i3_obs, i3_flat, 251000 + ci, 2000)
delta_i2 = float(i2_diff["estimate"])
delta_i3 = float(i3_diff["estimate"])
j3_deb = (
    float(math.sqrt(6.0) * delta_i3 / max(delta_i2 ** 1.5, 1.0e-15))
    if delta_i2 > 1.0e-15 else None
)
geom = obs["waist_geometry"]
cv_geom = float(geom["cv_geom"])
cv_weyl = float(geom["cv_geom_weyl_weak"])
eta_raw = float(dip_obs / max(cv_geom, 1.0e-15))
eta_weyl = float(delta_dip / cv_weyl) if cv_weyl > 1.0e-15 else None
```

逐项审计：

- `Delta_Weyl=sqrt(max(0,mu_obs^2-mu_flat^2))` 与 v1 的非负平方根去噪口径一致；但它在 `mu_obs<=mu_flat` 时返回 0，存在非负截断，不能当作无偏线性振幅。
- 对 SdS(Λ>0)，控制组 `_control_id` 指向同 Λ 的 `M=0` 纯 dS；对 RN 指向 Mink；控制选择逻辑明确且无标签泄露。
- `eta_raw=dipole/cv_geom_opt` 是旧 v1 原始比值；`eta_weyl=Delta_Weyl/cv_geom_weyl_weak` 将几何量改为纯 Weyl 轴椭球 CV，避免把 Λ 的 Ricci 几何直接塞进分母；该命名和分母定义必须在报告中明确区分。
- `I2/I3` 先按观测与对照独立 bootstrap 后相减，数值上无分母发散；`J3_debiased_from_means` 仅在 `Delta_I2>0` 时定义。
- 潜在统计风险：`Delta_Weyl` 使用 3 个种子的均值平方再截断，弱信号下存在正偏差；当前 pilot 的 158% spread 不能解释为物理 Λ 敏感性，必须和 Mink/dS 噪声尺度并列。

## 3. 弱波降方差、3-fold 交叉拟合、GLS/投影与预算实现

来源：`scripts/v2_weak_wave_variance.py`

```python
def _spectral_feature(mu: Sequence[float]) -> np.ndarray:
    top = np.asarray(mu[:3], dtype=np.float64)
    mean3 = max(float(top.mean()), 1.0e-15)
    delta = (top - mean3) / mean3
    return np.array([delta[0], delta[1]], dtype=np.float64)


def _fit_team(
    mink: Sequence[Dict[str, Any]],
    cal: Sequence[Dict[str, Any]],
    cv_cal: float,
) -> Dict[str, Any]:
    Xm = np.vstack([_spectral_feature(rec["mu"]) for rec in mink])
    Xc = np.vstack([_spectral_feature(rec["mu"]) for rec in cal])
    dip_m = np.asarray([rec["features"]["dipole_cv"] for rec in mink], dtype=np.float64)
    dip_c = np.asarray([rec["features"]["dipole_cv"] for rec in cal], dtype=np.float64)
    mu_x = Xm.mean(axis=0)
    cov = np.cov(Xm, rowvar=False, ddof=0)
    cov = cov + (0.10 * max(float(np.trace(cov)) / 2.0, 1.0e-12) + 1.0e-12) * np.eye(2)
    inv = np.linalg.inv(cov)
    direction = Xc.mean(axis=0) - mu_x
    denom = float(direction @ inv @ direction)
    if denom <= 1.0e-15:
        raise AssertionError("degenerate calibration direction")
    w_proj = (inv @ direction) / denom
    mu_dip = float(dip_m.mean())
    raw_cal_delta = float(dip_c.mean() - mu_dip)
    if abs(raw_cal_delta) <= 1.0e-12:
        raise AssertionError("zero raw calibration response")
    raw_scale = float(cv_cal / raw_cal_delta)

    raw_m = raw_scale * (dip_m - mu_dip)
    proj_m = cv_cal * ((Xm - mu_x) @ w_proj)
    cov2 = np.cov(np.column_stack([raw_m, proj_m]), rowvar=False, ddof=0)
    cov2 = cov2 + (0.10 * max(float(np.trace(cov2)) / 2.0, 1.0e-12) + 1.0e-12) * np.eye(2)
    inv2 = np.linalg.inv(cov2)
    raw_cal = raw_scale * (dip_c - mu_dip)
    proj_cal = cv_cal * ((Xc - mu_x) @ w_proj)
    signal = np.array([float(raw_cal.mean()), float(proj_cal.mean())], dtype=np.float64)
    denom2 = float(signal @ inv2 @ signal)
    w_gls = (inv2 @ signal) * (float(cv_cal) / denom2)
    return {
        "mu_x": mu_x, "mu_dip": mu_dip, "w_proj": w_proj,
        "raw_scale": raw_scale, "w_gls": w_gls, "cv_cal": float(cv_cal),
        "calibration_direction": direction,
    }


def _apply_team(rec: Dict[str, Any], team: Dict[str, Any]) -> Dict[str, float]:
    x = _spectral_feature(rec["mu"])
    dip = float(rec["features"]["dipole_cv"])
    raw_dipole_delta = float(dip - team["mu_dip"])
    raw_cv = float(team["raw_scale"] * raw_dipole_delta)
    proj = float(team["cv_cal"] * ((x - team["mu_x"]) @ team["w_proj"]))
    gls = float(team["w_gls"][0] * raw_cv + team["w_gls"][1] * proj)
    return {
        "raw_dipole_delta": raw_dipole_delta, "raw_cv": raw_cv,
        "projected_cv": proj, "gls_cv": gls,
    }


def _crossfit_mink(
    mink: Sequence[Dict[str, Any]],
    cal: Sequence[Dict[str, Any]],
    cv_cal: float,
) -> Dict[str, np.ndarray]:
    n = len(mink)
    keys = ("raw_dipole_delta", "raw_cv", "projected_cv", "gls_cv")
    out = {key: np.empty(n, dtype=np.float64) for key in keys}
    for fold in range(3):
        test_idx = [i for i in range(n) if i % 3 == fold]
        train_idx = [i for i in range(n) if i % 3 != fold]
        cal_train_idx = [i for i in range(len(cal)) if i % 3 != fold]
        team = _fit_team(
            [mink[i] for i in train_idx],
            [cal[i] for i in cal_train_idx],
            cv_cal,
        )
        for i in test_idx:
            values = _apply_team(mink[i], team)
            for key in keys:
                out[key][i] = values[key]
    return out


def _budget(fit: Dict[str, Any], response: float) -> Dict[str, float]:
    target_noise = float(response) / TARGET_SNR
    n_single = (float(fit["c"]) / target_noise) ** (1.0 / float(fit["alpha"]))
    n_per = (float(fit["c"]) / (target_noise * math.sqrt(K_ENSEMBLE))) ** (
        1.0 / float(fit["alpha"])
    )
    return {
        "target_noise": target_noise,
        "single_diamond_N_req": float(n_single),
        "ensemble_N_per_diamond": float(n_per),
        "ensemble_total_elements": float(K_ENSEMBLE * n_per),
    }
```

逐项审计：

- **无数据泄露**：3-fold 中测试折 Mink 不参与 `mu_x/mu_dip/cov`；校准向量只用训练折 ppWave；`_apply_team` 对测试折只读取固定参数。
- **`raw_cv` 单位正确**：`raw_scale=cv_cal/(dip_cal_mean-dip_flat_mean)`，使校准点响应等价于 `cv_cal`；`w_proj` 满足 `w_proj^T(mean_cal-mean_mink)=1`，因此投影幅度在弱线性校准下以 CV 为单位。
- **GLS 校准单位正确**：`w_gls` 使 `w_gls^T signal=cv_cal`，与 raw/proj 同量纲；零信号下三者均以训练 Mink 约束为中心。
- **已确认统计漏洞（必须修）**：当前 `_budget` 用线性 `response/sqrt(K)` 直接求解 (c n^{-\alpha}=\text{response}/(\text{SNR}\sqrt K))。但非负标量 `dipole_cv` 的弱场期望是
  \[
  E[\text{dipole\_cv}(s)]-f(n)
  \approx \sqrt{f(n)^2+(\eta_{\mathrm{Jac}}s)^2}-f(n),
  \]
  当 \(\eta s\ll f\) 时线性信号会消失而正交底仍以 \(O(s^2/f)\) 存在。旧 `K=8 -> 8.978e4` 因此属于 **over-optimistic / biased** 口径，Task 2.2b 必须废弃并并排给出正交校正、ΔI2 与原始口径。
- **另一限制**：当前 `_fit_power` 只使用 4 个 n 档，bootstrap `alpha` 置信区间很宽；样本预算外推必须同时报告对 `alpha` 的敏感性，不能只报点估计。

## 4. 初步审计结论与后续验证状态

1. 连续极限光学求解器的度规、Binet 残差和首积分公式未发现代数错误；第 5 节的零噪声扫描给出 SdS 约 1.6%–2.5% 的 Λ 漂移与 RN 精确 `c_Q=1.296`。
2. `Delta_Weyl`/`eta_Weyl` 定义可复现；其非负截断和光学腰围协议坐标依赖性已写入正文和详细报告。
3. 弱波旧线性预算的正交叠加漏洞已确认并在 `scripts/v2_weak_wave_variance.py` 中修正；旧的 `8.978e4` 已明确标记为 DEPRECATED_OVER_OPTIMISTIC。
4. 生产级 `--preset production`、RN 外视界安全断言、独立输出目录与 `--smoke` 断点接口已实现并完成冒烟验证。

<!-- OPTICAL_CHECK_START -->
## 5. Step 2 确定性光学腰围检查（20×64 FP64，零撒点）

连续极限扫描耗时（不含 Python/PyTorch 启动）：`4.901 s`。全部几何由 `static_spherical_waist_geometry_batch` 一次性求解；结果文件：`v2_outputs/mixed_curvature_prod/optical_check.json`。

### 5.1 SdS 固定 M 的 Λ 漂移

| r0 | Lambda | cv_geom_opt | cv_geom_weyl_weak | M/r0^3 | 相对 Lambda=0 漂移 | M=0 纯 dS cv_geom_opt |
| --- | --- | --- | --- | --- | --- | --- |
| 3.2 | 0 | 0.1004 | 0.08991 | 0.03052 | 0 | 0 |
| 3.2 | 0.005 | 0.1013 | 0.08991 | 0.03052 | 0.008959 | 5.653e-5 |
| 3.2 | 0.01 | 0.102 | 0.08991 | 0.03052 | 0.01616 | 2.288e-4 |
| 3.2 | 0.02 | 0.1029 | 0.08991 | 0.03052 | 0.02463 | 9.385e-4 |
| 4 | 0 | 0.05296 | 0.04604 | 0.01562 | 0 | 0 |
| 4 | 0.005 | 0.05327 | 0.04604 | 0.01562 | 0.005689 | 8.919e-5 |
| 4 | 0.01 | 0.05326 | 0.04604 | 0.01562 | 0.005521 | 3.648e-4 |
| 4 | 0.02 | 0.05211 | 0.04604 | 0.01562 | -0.01609 | 0.00153 |

| r0 | 最大相对漂移 | 展宽 | 相对漂移对 Lambda 斜率 |
| --- | --- | --- | --- |
| r0=3.2 | 0.02463 | 0.02463 | 1.205 |
| r0=4.0 | 0.01609 | 0.02178 | -0.8936 |

解释：固定 `M=1` 时 electric Weyl 振幅 `M/r0^3` 不变，但 `cv_geom_opt` 随 Λ 出现约 `1.6%–2.5%` 的非零漂移。该量来自静态光学腰围本身对 Λ/Ricci 体积项及高阶光学的响应，不是纯 Weyl 轴椭球 CV；因此任何有限 Λ 下的 `eta_Jac` 必须同时报告 `eta_raw` 与纯 Weyl 分母的 `eta_Weyl`。

### 5.2 RN 固定 M 的 Q/M 扫描与外视界安全

| r0 | Q/M | r_min | r_plus | r_min-r_plus | cv_geom_opt | cv_geom_weyl_weak | W=M/r0^3-Q^2/r0^4 | Q^2/r0^4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3.2 | 0 | 2.251 | 2 | 0.2505 | 0.1004 | 0.08991 | 0.03052 | 0 |
| 3.2 | 0.4 | 2.203 | 1.917 | 0.2866 | 0.0941 | 0.08542 | 0.02899 | 0.001526 |
| 3.2 | 0.6 | 2.142 | 1.8 | 0.3417 | 0.08626 | 0.0798 | 0.02708 | 0.003433 |
| 3.2 | 0.8 | 2.051 | 1.6 | 0.4511 | 0.07523 | 0.07193 | 0.02441 | 0.006104 |
| 3.2 | 0.9 | 1.993 | 1.436 | 0.557 | 0.06844 | 0.06715 | 0.02279 | 0.007725 |
| 3.2 | 0.95 | 1.96 | 1.312 | 0.6479 | 0.0647 | 0.06455 | 0.02191 | 0.008607 |
| 4 | 0 | 2.665 | 2 | 0.6654 | 0.05296 | 0.04604 | 0.01562 | 0 |
| 4 | 0.4 | 2.634 | 1.917 | 0.7174 | 0.05024 | 0.04419 | 0.015 | 6.250e-4 |
| 4 | 0.6 | 2.594 | 1.8 | 0.7939 | 0.04682 | 0.04189 | 0.01422 | 0.001406 |
| 4 | 0.8 | 2.536 | 1.6 | 0.9363 | 0.042 | 0.03867 | 0.01312 | 0.0025 |
| 4 | 0.9 | 2.5 | 1.436 | 1.065 | 0.03905 | 0.03671 | 0.01246 | 0.003164 |
| 4 | 0.95 | 2.481 | 1.312 | 1.168 | 0.03743 | 0.03565 | 0.0121 | 0.003525 |

| 拟合 | c_Q | alpha | beta | R² | SSE |
| --- | --- | --- | --- | --- | --- |
| best | 1.296 | 0.002156 | 3.226 | 0.9999 | 6.067e-7 |
| pure Weyl | 1 | 1.291e-4 | 3.174 | 0.9843 | 8.306e-5 |
| 4/3 Riemann | 1.333 | 0.002552 | 3.226 | 0.9996 | 1.933e-6 |

- 12 点联合最小二乘的最佳有效系数 `c_Q=1.296`（R²=`0.9999`），位于 `c_Q=1`（纯电性 Weyl）与 `c_Q=4/3`（全黎曼潮汐各向异性）之间，更接近 4/3。
- 物理含义：RN 虽有 `R=0`，但电磁能动张量使无迹 Ricci 非零；对静态类时观测者，`R_{mu nu} k^mu k^nu != 0` 的各向异性聚焦进入光学度规 `g_ij/f(r)`，因此因果菱形腰围同时响应 Weyl 与无迹 Ricci。`c_Q` 明显大于 1 正是这一效应，不能把 `cv_geom_opt` 当成纯 Weyl 几何。

<!-- OPTICAL_CHECK_END -->

## 6. v1 弱波基线复算差异归因（`1.199e6/1.190e6` vs `2.235e6/1.883e6`）

### 6.1 代码位置

- v1 发布口径：`scripts/exp12b_referee_extensions.py::_collect_bombelli_scaling`（第 483–555 行），从 Exp 09–12b 读取 10 个汇总点，并固定 `k_rep=8`、`h0=1e-2`、`target_snr=3`。
- v2 复算口径：`scripts/v2_weak_wave_variance.py` 中 `N_LEVELS=(2000,5000,10000,15000)`、`N_MINK=24`（第 30–31 行），第 527–576 行按 4 个 n 档的 24 个新 Mink 样本均值拟合 `v1_raw_mean_floor_current`；预算函数 `_budget` 在第 252–263 行。

### 6.2 不变项：预算公式、单位与 eta_Jac 完全一致

| 项 | v1 发布 | v2 当前复算 | 是否一致 |
|---|---:|---:|---|
| `eta_Jac` | 0.9068501502492723 | 0.9068501502492723 | 一致 |
| `h0` | 0.01 | 0.01 | 一致 |
| `target_snr` | 3.0 | 3.0 | 一致 |
| `target_noise=eta*h0/3` | 0.0030228338341642407 | 0.0030228338341642407 | 一致 |
| `K` | 8 | 8 | 一致 |
| 预算公式 | `(c/(target_noise*sqrt(K)))^(1/alpha)` | 同式 | 一致 |

因此差异不可能来自 `eta_Jac`、解析 `CV_geom`、单位或 SNR 定义；它只可能来自 `sigma_flat(n)=c n^-alpha` 的拟合输入。

### 6.3 拟合输入逐档对照

v1 使用 Exp 09–12b 的 10 个**实验级汇总点**，每个点等权：n=2000（Exp10）、5000（Exp10）、10000（Exp09/Exp10/Exp12D 共 3 点）、15000（Exp10/Exp11/Exp12A/Exp12b 共 4 点）、20000（Exp10）。当前复算对 n=2000/5000/10000/15000 各 24 个新 Mink 样本求均值，再以 4 个 n 档等权拟合，且没有 n=20000。

| n | v1 行数与均值 | v2 当前 24 样本均值 | 相对差 |
|---:|---:|---:|---:|
| 2000 | 1 行，0.07634 | 0.07008 | -8.19% |
| 5000 | 1 行，0.04815 | 0.05158 | +7.12% |
| 10000 | 3 行，均值 0.03977 | 0.03040 | -23.56% |
| 15000 | 4 行，均值 0.02951 | 0.02714 | -8.02% |
| 20000 | 1 行，0.02668 | 未采样 | -- |

结果：

| 拟合 | c | alpha | R² | 单菱形 N_req | K=8 总元素 |
|---|---:|---:|---:|---:|---:|
| v1 发布 | 2.5890257 | 0.4619014 | 0.897683 | 2.234797e6 | 1.882562e6 |
| v2 当前 4 档复算 | 3.2257018 | 0.4981460 | 0.967835 | 1.199392e6 | 1.190145e6 |
| 仅替换 c，保留 v1 alpha | 3.2257018 | 0.4619014 | -- | 3.597210e6 | 3.030240e6 |
| 仅替换 alpha，保留 v1 c | 2.5890257 | 0.4981460 | -- | 7.713912e5 | 7.654441e5 |

结论：`c` 上升使预算变大，`alpha` 向更大衰减指数移动又使预算变小；二者部分抵消，最终得到 `1.199e6/1.190e6`。这是**拟合样本设计与权重不同**造成的口径变化，不是代码公式错误或 `eta_Jac` 被改动。

### 6.4 对外表述规则

- 论文基线必须继续使用 v1 已冻结数据与 `2.235e6/1.883e6`，标记为“v1 原发布口径”。
- v2 新预算必须并排说明其噪声拟合来源（4 n 档、24 Mink/档或后续更全数据），不得把 `1.199e6/1.190e6` 直接冒充 v1 复现。
- Task 2.2b 的诚实预算 B/C（`6.279e5/5.669e5`）使用 v2 当前噪声拟合，并已注明相对 v1 原口径的变化来源。
