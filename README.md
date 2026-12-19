# Large Language Models that Learn from Experiments for Autonomous Materials Discovery

This is the official code repository for the paper *Large Language Models that Learn from Experiments for Autonomous Materials Discovery*.

<p align="center">
  <a href="figures/fig1.png"><img src="figures/fig1.png" width="460" alt="Intern-S1-Mat links literature-guided design, performance prediction and closed-loop catalyst optimization with MatBot-ET"></a>
</p>

## Main Results

### Literature-guided catalyst design

S1-Mat-Dsgn drew on **3,346 publications** to propose **100 oxyhydroxide catalysts** for the oxygen evolution reaction (OER). At 100 mA cm⁻², the median overpotential was **288.9 mV** for the synthesized candidates and **345.6 mV** for the literature records.

<p align="center">
  <a href="figures/fig2.png"><img src="figures/fig2.png" width="410" alt="MOOSE-Chem design workflow, literature records, overpotential distributions and configurational entropy"></a>
</p>

### Overpotential prediction and pairwise ranking

S1-Mat-Pred achieved a mean absolute error of **13.4 mV** on 90 held-out measurements. It identified the catalyst with the lower overpotential in **91.7%** of 1,000 pairs measured at the same current density.

<p align="center">
  <a href="figures/fig3.png"><img src="figures/fig3.png" width="600" alt="S1-Mat-Pred architecture, measured versus predicted overpotentials and model comparisons"></a>
</p>

### Five rounds of closed-loop optimization

S1-Mat-Opt guided five rounds of synthesis and testing on MatBot-ET, starting from ten catalysts. At 100 mA cm⁻², the mean measured overpotential fell from **269.0 mV** in round 1 to **249.5 mV** in round 5. The best catalyst, Fe<sub>0.27</sub>Co<sub>0.30</sub>Ni<sub>0.27</sub>Ce<sub>0.11</sub>Sm<sub>0.05</sub>OOH, reached **235.9 mV**.

<p align="center">
  <a href="figures/fig4.png"><img src="figures/fig4.png" width="600" alt="Composition edits, simulated optimization, measured overpotentials and polarization curves"></a>
</p>

### Exploration of composition space

Under the same design constraints, **34 of 100** S1-Mat-Opt candidates fell outside the contour enclosing approximately 80% of the Intern-S1-Mini candidates in the two-dimensional PCA projection.

<p align="center">
  <a href="figures/fig5.png"><img src="figures/fig5.png" width="640" alt="PCA projection, distance distributions and the five-round trajectory of the best catalyst"></a>
</p>

## Quick Start

### 1. Train S1-Mat-Pred

Combine electrochemical measurements of the initial candidates with literature records to construct separate training sets for overpotential regression and pairwise ranking. Split the data by material so that measurements of the same catalyst at different current densities stay in the same partition.

Both tasks use the language backbone of Intern-S1-Mini as an encoder. Attention pooling combines token representations into a single vector for a prediction head with three hidden layers. Training updates the last four Transformer blocks, the attention pooling query and the task-specific head.

#### Overpotential regression

```bash
python -m oer.s1_mat_pred.train \
  "$PRED_BACKBONE" eta "$ETA_TRAIN" runs/pred/eta --holdout "$ETA_TEST" \
  --epochs 25 --batch-size 4 --accumulation 4 \
  --max-length 768 --unfrozen 4 --drop-last
```

Each record describes a measurement at a specified current density. The model takes the catalyst description and current density as inputs and learns to predict the measured overpotential in mV by minimizing the Laplace negative log-likelihood. Training saves the regression checkpoint to `runs/pred/eta/final.pt`.

#### Pairwise ranking

```bash
python -m oer.s1_mat_pred.train \
  "$PRED_BACKBONE" rank "$RANK_TRAIN" runs/pred/rank --holdout "$RANK_TEST" \
  --epochs 25 --batch-size 4 --accumulation 4 \
  --max-length 768 --unfrozen 4
```

Each pair contains two catalysts measured at the same current density. The model estimates the probability that catalyst B has a lower overpotential than catalyst A and minimizes binary cross-entropy. Training saves the ranking checkpoint to `runs/pred/rank/final.pt`.

### 2. Train S1-Mat-Opt

S1-Mat-Opt learns to adjust the metal composition of a catalyst to lower its overpotential.

```bash
python -m oer.s1_mat_opt.train \
  "$POLICY_BACKBONE" "$INITIAL_STATES" runs/opt \
  --instruction "$EDIT_INSTRUCTION" \
  --pred-backbone "$PRED_BACKBONE" \
  --values runs/pred/eta/final.pt --preferences runs/pred/rank/final.pt
```

For more information, visit the [project folder on Google Drive](https://drive.google.com/drive/folders/1Lg6weECbGnBpDSrVMVmlitO92JnbPwU7?usp=sharing).
