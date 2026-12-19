# Architecture

## End-to-end flow

```mermaid
flowchart LR
    A[Raw agile user stories<br/>text, label] --> B[Preprocessing<br/>Fig. 1]
    B --> C{Stratified split<br/>70 / 15 / 15}
    C -->|train| D[Class-aware augmentation<br/>T5 paraphrase · back translation · templates<br/>+ quality filter]
    C -->|val| V[(Validation)]
    C -->|test| T[(Test)]
    D --> E1[BERT]
    D --> E2[DeBERTa]
    D --> E3[T5]
    D --> E4[ELECTRA]
    E1 & E2 & E3 & E4 -->|P_m ∈ R^{1×8}| S[Concatenate<br/>S ∈ R^{1×32}]
    S --> M[Hybrid meta-model]
    V -.->|early stopping<br/>temperature T| M
    M --> O[Class + confidence<br/>low confidence → analyst review]
```

## Hybrid meta-model

```mermaid
flowchart TB
    S["S (4 × 8)<br/>rows = BERT, DeBERTa, T5, ELECTRA"] --> K["confidence features κ<br/>max · margin · certainty"]
    S --> D["Dense, row-wise<br/>H = φ(S W_D + b_D)  (Eq. 14)"]
    D --> P["+ model embedding"]
    K --> G["gate γ = σ(MLP(κ))<br/>+ confidence embedding"]
    G --> P
    P --> A["Multi-head self-attention (Eqs. 16–20)<br/>scores = QKᵀ/√d + λ·log γ_key"]
    G -.-> A
    A --> R["Residual + LayerNorm"]
    R --> F["Flatten → g ∈ R^{1×4d} (Eq. 21)"]
    F --> DR["Dropout ρ (Eq. 23)"]
    DR --> FC["FC 128 → 64 → 8 (Eq. 24)"]
    FC --> SM["Softmax(z / T) (Eqs. 25, 29)"]
    SM --> Y["ŷ = argmax, Conf = max (Eqs. 27, 28)"]
```

## Leakage-free stacking (default `oof` strategy)

```
original training stories ──► 5 stratified folds
for k in 1..5:
    train base model on folds ≠ k  (+ augmented variants whose source is in folds ≠ k)
    predict fold k                 → out-of-fold probabilities
train base model on all training data (+ all augmentation) → validation & test probabilities

meta-model:  fit on OOF(train) · early-stop + temperature on validation · report on test
```

Cost: (K + 1) fine-tuning runs per base model. `configs/experiments/holdout_stacking.yaml` uses one run per model and trains the meta-model on validation predictions instead.

## Repository layout

```
src/reqstack/
  data/            labels, loader, preprocessing, splitting, torch datasets, synthetic generator
  augmentation/    t5_paraphrase, back_translation, template_variation, quality_filter, pipeline
  models/base/     learner ABC, encoder_classifier, t5_classifier, registry, tiny (offline)
  models/meta/     confidence, attention, hybrid_meta_model
  fusion/          stacking matrix, voting / averaging / LR-stacking baselines
  training/        base_trainer, oof (cross-fitting), meta_trainer, callbacks
  calibration/     temperature scaling, ECE / MCE / reliability bins
  evaluation/      metrics, per-class reports, statistics (bootstrap, McNemar)
  baselines/       TF-IDF classical models
  explain/         attention and disagreement analysis
  inference/       ReqStackPredictor
  visualization/   all result figures
  api/             FastAPI service (REST + Jira webhook)
  pipeline.py      stage functions used by scripts and notebooks
```
