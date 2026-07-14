# Physics-Informed Loss & Crop-Model Coupling — Deep Dive

> How to make an ML reconstruction obey the laws of soil physics and plant
> biology, rather than just fitting numbers. This is the "scientific background"
> pillar, made concrete.

---

## 1. Why physics-informed at all?

A plain ML gap-filler minimizes only **data error** — it will happily produce a
soil-moisture curve that gains water on a dry, rain-free day, or an NDVI trace
that peaks before the crop has emerged. These are *physically impossible* but
*numerically cheap*. The fix is to add terms to the loss that penalize
violations of known physical laws, so impossible reconstructions become
expensive and the optimizer avoids them.

```
Total loss  =  Data loss            (fit the observations)
            +  λ_phys · Physics loss (obey balance equations)
            +  λ_bound · Boundary loss (stay within physical limits)
            +  λ_mono · Monotonicity/phenology loss (respect growth stages)
```

The `λ` weights trade off "trust the data" vs. "trust the physics" — tune them
on a hold-out set where you know the truth.

---

## 2. The governing equations

### 2.1 Soil-water balance (mass conservation)

The bedrock constraint. Change in soil moisture must equal water in minus water out:

```
ΔS/Δt  =  P  +  I  −  ET  −  D  −  R
```

| Term | Meaning | Source |
|------|---------|--------|
| `S`  | soil water storage | reconstructed |
| `P`  | precipitation | weather feed |
| `I`  | irrigation | farmer notes (human touch!) |
| `ET` | evapotranspiration | Penman-Monteith / crop coeff. |
| `D`  | deep drainage | soil hydraulic model |
| `R`  | runoff | terrain + intensity |

**Physics loss:** the squared residual of this equation across the reconstructed
series. If the net predicts an `S(t)` that doesn't balance, it is penalized.

### 2.2 Reference evapotranspiration — Penman-Monteith (FAO-56)

`ET₀` is the atmospheric water demand and is *derived*, not free:

```
ET₀ = [ 0.408·Δ·(Rn − G) + γ·(900/(T+273))·u₂·(es − ea) ]
      ─────────────────────────────────────────────────────
                 Δ + γ·(1 + 0.34·u₂)
```

where `Δ` = slope of vapor-pressure curve, `Rn` = net radiation, `G` = soil heat
flux, `γ` = psychrometric constant, `u₂` = wind, `(es − ea)` = vapor-pressure
deficit. Actual crop ET = `ET₀ × Kc × Ks`, where `Kc` is the crop coefficient
(stage-dependent) and `Ks` is a water-stress factor (0–1). This is where crop
science enters the water balance.

### 2.3 Energy balance (closure check)

```
Rn  =  H  +  LE  +  G
```

Net radiation splits into sensible heat `H`, latent heat `LE` (= ET energy), and
ground heat `G`. Reconstructed thermal/ET fields should close this budget — a
useful secondary validation gate for remote-sensing reconstructions.

### 2.4 Phenology / growth-stage constraints

Encode the shape agronomists expect. A robust choice is the **double-logistic**
NDVI model:

```
NDVI(t) = NDVImin + (NDVImax − NDVImin) ·
          [ 1/(1+e^(−m·(t−S))) − 1/(1+e^(n·(t−A))) ]
```

`S` = green-up date, `A` = senescence date, `m,n` = rates. A reconstruction that
deviates from a plausible double-logistic without a logged stress event is
penalized (or flagged for human review).

**Growing-Degree-Days (GDD)** anchors stage timing:

```
GDD = Σ max(0, (Tmax + Tmin)/2 − Tbase)
```

Stages (emergence, flowering, maturity) occur at known GDD accumulations per
crop — so the reconstruction's phenology can be checked against thermal time,
not just calendar days.

---

## 3. Encoding constraints in the loss (PyTorch pattern)

```python
# sm_pred: reconstructed soil moisture over the season (requires_grad)
# rain, et0: observed drivers ; fc, wp: field capacity / wilting point

# (a) Water-balance residual — the core physics term
et_actual = et0[1:] * torch.clamp((sm_pred[:-1] - wp) / (fc - wp), 0, 1)  # Ks factor
drainage  = torch.clamp(sm_pred[:-1] + rain[1:] - fc, min=0) * 0.5
expected  = sm_pred[:-1] + rain[1:] - et_actual - drainage
phys_loss = ((sm_pred[1:] - expected) ** 2).mean()

# (b) Boundary term — stay between wilting point and saturation
bound_loss = (torch.relu(wp - sm_pred) + torch.relu(sm_pred - (fc + 5))).mean()

# (c) Smoothness/phenology — penalize non-physical jumps
mono_loss = (torch.diff(sm_pred, n=2) ** 2).mean()

loss = data_loss + 1.0*phys_loss + 5.0*bound_loss + 0.1*mono_loss
```

The `Ks = clamp((S−wp)/(fc−wp))` term is the water-stress coefficient from §2.2 —
that single line is where **plant physiology constrains the optimizer**.

---

## 4. Coupling to a crop-growth model (DSSAT / APSIM)

Physics-in-the-loss handles *conservation*. Full **crop models** (DSSAT, APSIM,
AquaCrop) simulate the whole soil-plant-atmosphere system and are the gold
standard for physical consistency. Three ways to couple them to the ML:

### Pattern A — Simulator as data augmenter
Run the crop model across many weather/soil/management scenarios to generate
**physically-perfect synthetic trajectories**. Pre-train the ML on these, then
fine-tune on sparse real data. Fills the "not enough labels" gap while baking in
physics.

### Pattern B — Simulator as a differentiable/soft prior
Use crop-model output as a **prior mean** the ML is penalized for departing from:

```
prior_loss = ((ml_output − cropmodel_output) ** 2).mean()
loss += λ_prior * prior_loss
```

The ML corrects the crop model where real data contradicts it, but can't wander
into physical nonsense where data is absent.

### Pattern C — Simulator as a validation gate
Reconstruction is accepted only if, when fed into the crop model, it produces
consistent downstream state (e.g. plausible end-of-season biomass/yield). A
post-hoc physical audit rather than a training term.

### On SageMaker
- Run DSSAT/APSIM inside a **SageMaker Processing job** (bring-your-own container)
  to generate scenario libraries in parallel → write to S3.
- Use the library to pre-train (Pattern A) in a **Training job**.
- Wire the prior/gate (B/C) into the training loop or the validation step.

---

## 5. Data assimilation view (optional, powerful)

Reconstruction is closely related to **data assimilation** — the technique
weather agencies use to blend models with observations. The **Ensemble Kalman
Filter (EnKF)** is the workhorse:

1. Run an ensemble of crop-model states forward (the *forecast*).
2. When an observation arrives (e.g. a clear-sky NDVI or a soil probe reading),
   nudge the ensemble toward it, weighted by their relative uncertainties.
3. The updated ensemble mean is your reconstruction; its spread is the
   uncertainty band — physically-grounded by construction.

This gives you reconstruction **and** honest uncertainty from the same
mechanism, and it's the most scientifically defensible option when a good crop
model exists.

---

## 6. Uncertainty — non-negotiable

Every reconstructed value must ship with a confidence band. Options, cheapest to
richest:

| Method | Gives you | Cost |
|--------|-----------|------|
| Gaussian Process | closed-form ±σ per point | low |
| MC Dropout | approximate posterior via sampling | low |
| Deep Ensembles | robust spread from N models | medium |
| Bayesian NN / EnKF | full posterior | high |

A reconstruction without uncertainty is scientifically misleading — a wide band
over a long cloud gap is the model being *honest*, and it's exactly what routes
that period to an agronomist for review (closing the loop back to the human
touch pillar).

---

## 7. Validation gates (promote only if all pass)

1. **Hold-out accuracy** — mask known-good data, reconstruct, RMSE/MAE within bound.
2. **Mass balance** — water-balance residual ≈ 0 across the series.
3. **Boundary** — no values below wilting point or above saturation.
4. **Phenology** — NDVI follows a plausible growth curve or a logged event explains the deviation.
5. **Energy closure** — `Rn ≈ H + LE + G` for thermal/ET reconstructions.
6. **Uncertainty calibration** — ~95% of held-out truths fall inside the 95% band.

Only a reconstruction that clears every gate is written to the curated S3 zone
and registered in the SageMaker Model Registry.

---

### TL;DR
Add physics as penalty terms (water balance, boundaries, phenology), let crop
models (DSSAT/APSIM) supply physically-perfect training data and priors, quantify
uncertainty on every value, and gate promotion on physical checks — not just
statistical error. That is what turns a curve-fitter into a scientifically
trustworthy reconstruction.
