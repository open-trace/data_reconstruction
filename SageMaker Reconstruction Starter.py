"""
============================================================================
Agricultural Data Reconstruction on SageMaker — STARTER SKELETON
============================================================================
A runnable-scaffold for reconstructing gappy agricultural time series
(e.g. per-field NDVI, soil moisture) with:
  (A) Gaussian Process gap-fill        -> fills gaps + gives uncertainty bands
  (B) A physics-informed neural net    -> obeys the soil-water balance
  (C) Hooks for the human-in-the-loop  -> Ground Truth review of anomalies

Designed to run either locally (for development on a small sample) or inside
a SageMaker Training / Processing job. The SageMaker-specific launch code is
included but commented, so this file runs standalone for experimentation.

Dependencies (all available in SageMaker's PyTorch/Sklearn images):
    numpy, pandas, scikit-learn, torch
============================================================================
"""

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# 0.  SYNTHETIC AGRICULTURAL DATA  (stand-in for your S3 curated dataset)
# ----------------------------------------------------------------------------
# In production, replace this block with a read from SageMaker Feature Store
# or a curated Parquet dataset in S3:
#     import awswrangler as wr
#     df = wr.s3.read_parquet("s3://my-bucket/curated/field_123/")
# ----------------------------------------------------------------------------

def make_synthetic_season(n_days=180, seed=7):
    """One growing season for one field: NDVI + weather drivers + soil moisture.
    NDVI follows a realistic phenology curve (emergence -> peak -> senescence).
    Then we knock holes in NDVI to simulate cloud gaps."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_days)

    # Phenology: double-logistic NDVI curve (a standard agronomic model)
    green_up = 1.0 / (1.0 + np.exp(-0.15 * (t - 40)))     # rise
    senesce  = 1.0 / (1.0 + np.exp(0.12 * (t - 140)))     # fall
    ndvi_true = 0.15 + 0.75 * green_up * senesce
    ndvi_true += rng.normal(0, 0.01, n_days)              # sensor noise

    # Weather drivers
    rain = rng.gamma(0.4, 6.0, n_days) * (rng.random(n_days) < 0.25)  # sparse rain events
    et0  = 3.0 + 2.0 * np.sin(2 * np.pi * (t - 30) / 365) + rng.normal(0, 0.3, n_days)
    et0  = np.clip(et0, 0.5, None)

    # Soil-water balance (the physical ground truth we want the NN to respect):
    #   SM[t] = SM[t-1] + Rain - ET_actual - Drainage
    sm = np.zeros(n_days)
    sm[0] = 25.0                     # % volumetric
    field_capacity, wilting = 35.0, 8.0
    for i in range(1, n_days):
        et_actual = et0[i] * np.clip((sm[i-1] - wilting) / (field_capacity - wilting), 0, 1)
        drainage  = max(0, sm[i-1] + rain[i] - field_capacity) * 0.5
        sm[i] = sm[i-1] + rain[i] - et_actual - drainage
        sm[i] = np.clip(sm[i], wilting, field_capacity + 5)

    df = pd.DataFrame({"day": t, "ndvi_true": ndvi_true, "rain": rain,
                       "et0": et0, "soil_moisture": sm})

    # Simulate cloud gaps: satellite revisit ~5 days, plus random cloudy passes
    observed = (t % 5 == 0) & (rng.random(n_days) > 0.35)
    df["ndvi_obs"] = np.where(observed, df["ndvi_true"], np.nan)
    return df


# ----------------------------------------------------------------------------
# (A)  GAUSSIAN PROCESS GAP-FILL  — the defensible baseline with uncertainty
# ----------------------------------------------------------------------------
def gp_reconstruct(df, col_obs="ndvi_obs"):
    """Fit a GP to observed points, predict the full series + 95% band.
    GP is the right first tool: it interpolates smoothly AND tells you how
    uncertain each reconstructed value is (essential for scientific honesty)."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel

    obs = df.dropna(subset=[col_obs])
    X = obs["day"].values.reshape(-1, 1)
    y = obs[col_obs].values

    # RBF length-scale ~ phenological smoothness; White kernel = sensor noise
    kernel = ConstantKernel(1.0) * RBF(length_scale=15.0) + WhiteKernel(0.01)
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                  n_restarts_optimizer=3)
    gp.fit(X, y)

    Xfull = df["day"].values.reshape(-1, 1)
    mean, std = gp.predict(Xfull, return_std=True)
    out = df.copy()
    out["ndvi_gp_mean"] = mean
    out["ndvi_gp_lo"] = mean - 1.96 * std
    out["ndvi_gp_hi"] = mean + 1.96 * std
    return out, gp


# ----------------------------------------------------------------------------
# (B)  PHYSICS-INFORMED RECONSTRUCTION  — obey the soil-water balance
# ----------------------------------------------------------------------------
# The idea: train a small net to reconstruct soil moisture, but ADD a penalty
# term that punishes violations of the water-balance equation. The model is
# then not free to invent physically impossible trajectories.
# ----------------------------------------------------------------------------
def train_physics_informed_sm(df, epochs=400, lam_phys=1.0):
    import torch
    import torch.nn as nn

    d = torch.tensor(df["day"].values, dtype=torch.float32).reshape(-1, 1)
    d = (d - d.mean()) / d.std()
    rain = torch.tensor(df["rain"].values, dtype=torch.float32)
    et0  = torch.tensor(df["et0"].values, dtype=torch.float32)
    sm_true = torch.tensor(df["soil_moisture"].values, dtype=torch.float32)

    # Pretend we only observe soil moisture on 30% of days (sparse sampling)
    mask = torch.rand(len(sm_true)) < 0.30

    net = nn.Sequential(nn.Linear(1, 64), nn.Tanh(),
                        nn.Linear(64, 64), nn.Tanh(),
                        nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    fc, wp = 35.0, 8.0

    for ep in range(epochs):
        opt.zero_grad()
        sm_pred = net(d).squeeze()

        # 1) Data loss: match the sparse observations
        data_loss = ((sm_pred[mask] - sm_true[mask]) ** 2).mean()

        # 2) Physics loss: reconstructed series must satisfy the water balance
        #    residual = SM[t] - (SM[t-1] + Rain - ET_actual - Drainage)
        et_actual = et0[1:] * torch.clamp((sm_pred[:-1] - wp) / (fc - wp), 0, 1)
        drainage  = torch.clamp(sm_pred[:-1] + rain[1:] - fc, min=0) * 0.5
        expected  = sm_pred[:-1] + rain[1:] - et_actual - drainage
        phys_loss = ((sm_pred[1:] - expected) ** 2).mean()

        loss = data_loss + lam_phys * phys_loss
        loss.backward()
        opt.step()
        if ep % 100 == 0:
            print(f"  epoch {ep:4d}  data={data_loss.item():.3f}  "
                  f"phys={phys_loss.item():.4f}")

    df = df.copy()
    df["sm_reconstructed"] = net(d).squeeze().detach().numpy()
    return df, net


# ----------------------------------------------------------------------------
# (C)  HUMAN-IN-THE-LOOP HOOK  — route implausible reconstructions to experts
# ----------------------------------------------------------------------------
def flag_for_expert_review(df):
    """Return rows an agronomist should eyeball. Two triggers:
       - GP uncertainty band too wide (model is guessing)
       - NDVI drops sharply with no rain deficit to explain it (possible real
         stress event OR sensor error — a human must decide)."""
    wide = (df["ndvi_gp_hi"] - df["ndvi_gp_lo"]) > 0.20
    drop = df["ndvi_gp_mean"].diff() < -0.08
    flags = df[wide | drop][["day", "ndvi_gp_mean", "ndvi_gp_lo", "ndvi_gp_hi"]]
    # In production: write these to a SageMaker Ground Truth manifest in S3
    #   manifest = [{"source-ref": f"field123/day{r.day}"} for r in flags.itertuples()]
    return flags


# ----------------------------------------------------------------------------
# VALIDATION — the honest scorecard: mask known-good data, reconstruct, score
# ----------------------------------------------------------------------------
def holdout_score(df):
    """Hide a chunk of observed NDVI, reconstruct, measure error on the hidden
    points. This is your defensible accuracy metric."""
    truth = df.dropna(subset=["ndvi_obs"]).copy()
    hidden = truth.sample(frac=0.2, random_state=1).index
    probe = df.copy()
    probe.loc[hidden, "ndvi_obs"] = np.nan
    recon, _ = gp_reconstruct(probe)
    err = recon.loc[hidden, "ndvi_gp_mean"].values - df.loc[hidden, "ndvi_true"].values
    return dict(rmse=float(np.sqrt((err ** 2).mean())),
                mae=float(np.abs(err).mean()), n=int(len(hidden)))


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    print("== 0. Load / synthesize data ==")
    df = make_synthetic_season()
    print(f"   {df['ndvi_obs'].notna().sum()} / {len(df)} NDVI days observed "
          f"({df['ndvi_obs'].isna().mean():.0%} gaps)\n")

    print("== A. Gaussian Process gap-fill ==")
    df, gp = gp_reconstruct(df)
    print(f"   fitted kernel: {gp.kernel_}\n")

    print("== B. Physics-informed soil-moisture reconstruction ==")
    df, net = train_physics_informed_sm(df)
    sm_err = np.abs(df["sm_reconstructed"] - df["soil_moisture"]).mean()
    print(f"   mean |error| vs physical truth: {sm_err:.2f} %vol\n")

    print("== C. Flag anomalies for expert review ==")
    flags = flag_for_expert_review(df)
    print(f"   {len(flags)} day(s) flagged for agronomist review\n")

    print("== Validation: hold-out scorecard ==")
    print("  ", holdout_score(df))

    # ----- SageMaker launch (uncomment to run as a Training job) -------------
    # from sagemaker.pytorch import PyTorch
    # est = PyTorch(entry_point="agri_reconstruction_sagemaker_starter.py",
    #               role=sagemaker_role, framework_version="2.2",
    #               py_version="py310", instance_type="ml.m5.xlarge",
    #               instance_count=1,
    #               hyperparameters={"lam_phys": 1.0, "epochs": 400})
    # est.fit({"train": "s3://my-bucket/curated/"})
    # ------------------------------------------------------------------------
