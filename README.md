# ReqStack

**Transformer stacking ensemble with confidence-aware attention fusion for classifying Agile user stories into functional and non-functional requirements.**

Reference implementation of:

> S. Tabassum, N. Bibi, A. Kumail, T. Rana. *Improving Agile Software Engineering Practices via Automated Functional and Non-Functional Requirements Classification Using Ensemble Stacking.*

Four fine-tuned transformers (BERT, DeBERTa, T5 and ELECTRA) each produce a probability vector over 8 classes:

* FR (functional requirement)
* 7 ISO/IEC 25010 NFR categories: Compatibility, Maintainability, Security, Performance Efficiency, Portability, Reliability and Usability

A hybrid meta-model fuses the four vectors:

1. a row-wise dense layer
2. confidence-aware multi-head self-attention across the base models
3. dropout
4. fully connected layers
5. a temperature-scaled softmax

The output is a class plus a calibrated confidence. Low-confidence stories are flagged for analyst review.

```
user story ─► BERT ─────┐
           ├► DeBERTa ──┤  P_m ∈ R^{1×8}   S ∈ R^{1×32}    dense ─► confidence-aware   ─► dropout ─► FC ─► softmax(z/T)
           ├► T5 ───────┼──────────────────► concat ─────►  (Eq.14)  self-attention          (Eq.23)   (24)    (25, 29)
           └► ELECTRA ──┘                                            (Eqs.16–20)                               │
                                                                                               class + confidence (27, 28)
```

---

## Highlights

- **The complete paper is implemented.** That covers:
  - preprocessing (Fig. 1)
  - three-method class-aware augmentation with a six-check quality filter (Fig. 2, Table 9)
  - the four base learners (Table 2)
  - stacking (Eqs. 10–13)
  - the hybrid meta-model (Eqs. 14–28)
  - temperature calibration (Eq. 29)
  - every result table and figure (Tables 10–12, Figs. 4–6)

  [`docs/paper_to_code.md`](docs/paper_to_code.md) maps each equation, table and figure to its code.
- **Leakage-free stacking.** The meta-model learns from K-fold out-of-fold predictions. Augmented paraphrases always stay in the same fold as their source story.
- **Confidence-aware fusion.** A learned per-model reliability gate biases the attention toward the base models that are confident on each requirement.
- **Thesis-grade evaluation.**
  - accuracy, macro and weighted F1, ROC-AUC, log loss, ECE and MCE, Brier score, MCC
  - FR/NFR binary view and minority-NFR recall
  - bootstrap confidence intervals, paired bootstrap, McNemar test
  - attention and disagreement analysis
- **Baselines.** Six fusion strategies, including majority voting, averaging and logistic-regression stacking. Nine classical TF-IDF models, including classical stacking and voting.
- **Runs anywhere.** `configs/smoke.yaml` runs the whole pipeline offline on CPU in about 4 minutes, using a synthetic corpus and tiny random backbones. `configs/default.yaml` runs the real reproduction on GPU.
- **Deployable.** It includes a CLI predictor, a FastAPI service and a Jira webhook endpoint (§5, future work).

## Quick start

```bash
git clone <repo-url> ReqStack && cd ReqStack
pip install -e ".[all]"

bash scripts/run_smoke.sh        # offline end-to-end check (synthetic data, tiny models)
pytest -q                        # 58 tests
```

Full reproduction (put the corpus at `data/raw/agile_user_stories.csv` first; see [`docs/reproducing.md`](docs/reproducing.md)):

```bash
bash scripts/run_pipeline.sh                     # all stages, configs/default.yaml
python scripts/run_all.py --config configs/experiments/colab_t4.yaml   # single 16 GB GPU
```

Classify new stories with a trained run:

```bash
python scripts/10_predict.py --run outputs/run_default \
    --text "As a patient, I want my records encrypted so that my data stays private."
python scripts/10_predict.py --run outputs/run_default --input backlog.csv     # adds pred_label, confidence, needs_review
python scripts/11_serve_api.py --run outputs/run_default                       # REST API on :8000
```

```python
from reqstack.inference import ReqStackPredictor
p = ReqStackPredictor.from_run_dir("outputs/run_default", review_threshold=0.6)
p.predict_one("As a user, I want the dashboard to load in under two seconds.")
# Prediction(label='PE', label_name='Performance Efficiency', category='NFR', confidence=0.97, needs_review=False, ...)
```

## Pipeline

| # | Script | Paper | Output |
|---|---|---|---|
| 1 | `01_prepare_data.py` | §3.1–3.2, Fig. 1 | stratified 70/15/15 split, dataset stats |
| 2 | `02_augment_data.py` | §3.3, Fig. 2, Table 9 | augmented training split, Table 9 |
| 3 | `03_train_base_models.py` | §3.4, Table 2, Table 7 | fine-tuned models, OOF/val/test probabilities |
| 4 | `04_build_meta_features.py` | §3.5, Eqs. 10–11 | `meta_features.npz` (S ∈ ℝ^{N×32}) |
| 5 | `05_train_meta_model.py` | §3.6, Eq. 29 | hybrid meta-model with fitted temperature |
| 6 | `06_evaluate.py` | §4.2–4.5 | Tables 10–11, Figs. 5–6, fusion comparison, significance, `REPORT.md` |
| 7 | `07_ablation_study.py` | §4.6, Table 12 | ablation table + chart |
| 8 | `08_classical_baselines.py` | §2.2, §4 | TF-IDF baselines vs. transformers |
| 9 | `09_augmentation_study.py` | §4.1, Fig. 4 | effect of each augmentation method |
| – | `10_predict.py`, `11_serve_api.py` | §3.6.6, §5 | inference, REST service |

All stages read one YAML config and accept overrides, for example:

```bash
python scripts/05_train_meta_model.py --set meta.dropout=0.4 meta.num_heads=2 meta.use_confidence=false
```

## Notebooks

The notebooks are executed with the smoke config, so they open with outputs. Switch `CONFIG` in the first cell to `configs/default.yaml` for real runs. Each one works on Colab.

| Notebook | Content |
|---|---|
| `01_Exploratory_Data_Analysis` | Table 1, lengths, story structure, χ² terms per class, class-vocabulary overlap |
| `02_Preprocessing_and_Augmentation` | Fig. 1 stages, tokenisation, three augmenters, quality-filter decisions, Table 9, leakage check |
| `03_Base_Transformer_FineTuning` | one learner step by step, T5 verbaliser scoring, cross-fitting all four |
| `04_Stacking_and_Hybrid_Meta_Model` | stacking vector, architecture, training, gates and attention, fusion comparison |
| `05_Calibration_and_Evaluation` | temperature scaling from scratch, reliability, Tables 10–11, Figs. 5–6, significance |
| `06_Ablation_Study` | Table 12, dropout / width sensitivity |
| `07_Classical_ML_Baselines` | TF-IDF models vs. transformers, augmentation effect on SVM |
| `08_Interpretability_and_Inference` | attention by class, conflict resolution (Table 6), review-threshold sweep, predicting new stories |

## Repository layout

```
configs/            default.yaml (paper), smoke.yaml (CPU/offline), experiments/*.yaml
src/reqstack/
  data/             labels · loader · preprocessing · splitting · torch datasets · synthetic generator
  augmentation/     t5_paraphrase · back_translation · template_variation · quality_filter · pipeline
  models/base/      learner ABC · encoder_classifier (BERT/DeBERTa/ELECTRA) · t5_classifier · registry · tiny
  models/meta/      confidence · attention · hybrid_meta_model
  fusion/           stacking matrix · voting / averaging / LR-stacking baselines
  training/         base_trainer · oof cross-fitting · meta_trainer · callbacks
  calibration/      temperature scaling · ECE
  evaluation/       metrics · statistics
  baselines/        classical TF-IDF models
  explain/          attention & disagreement analysis
  inference/        ReqStackPredictor
  visualization/    result figures
  api/              FastAPI service + Jira webhook
  pipeline.py       stage functions shared by scripts and notebooks
scripts/            01–11 stage CLIs, run_all.py, run_pipeline.sh, run_smoke.sh
notebooks/          01–08
tests/              58 unit + integration tests
docs/               architecture · paper_to_code · reproducing
```

## Example output (smoke run)

These figures come from the **synthetic smoke configuration**. They show what the evaluation stage produces; they are *not* the paper's results. The synthetic test set has 3% injected label noise, so accuracy tops out near 0.97.

| Metric heatmap (Fig. 5 format) | Confusion matrix (Fig. 6 format) |
|---|---|
| ![](docs/figures/fig5_metric_heatmap.png) | ![](docs/figures/fig6_confusion_matrix.png) |
| **Attention between base models** | **Reliability diagram** |
| ![](docs/figures/attention_matrix.png) | ![](docs/figures/reliability_diagram.png) |

## Results reported in the paper (test set)

| Model | Accuracy | Macro-F1 | Weighted-F1 | ROC-AUC | Log loss | ECE |
|---|---|---|---|---|---|---|
| BERT | 0.933 | 0.879 | 0.932 | 0.969 | 0.251 | 0.062 |
| DeBERTa | 0.941 | 0.897 | 0.941 | 0.975 | 0.219 | 0.055 |
| T5 | 0.923 | 0.861 | 0.922 | 0.957 | 0.297 | 0.074 |
| ELECTRA | 0.936 | 0.889 | 0.935 | 0.972 | 0.236 | 0.059 |
| **Proposed ensemble** | **0.958** | **0.920** | **0.958** | **0.985** | **0.145** | **0.018** |

## Implementation notes

[`docs/paper_to_code.md`](docs/paper_to_code.md) lists the choices the paper leaves open and how this code makes them, each configurable. The main ones:

- out-of-fold level-1 data
- fold-consistent augmentation
- the exact form of confidence-aware attention
- model-identity embeddings
- verbaliser scoring for T5

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

MIT
