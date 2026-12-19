# Paper → code map

Every section, equation, table and figure of the paper, and where it lives in the repository.

## Method

| Paper | What | Code |
|---|---|---|
| §3.1, Table 1 | Dataset (10,006 agile user stories, 8 classes) | `src/reqstack/data/loader.py`, `data/labels.py` (`PAPER_DISTRIBUTION`) |
| §3.2, Fig. 1 (1) | Dataset inspection: columns, missing values, duplicates | `data/loader.py::inspect_dataset`, `load_dataset` |
| Fig. 1 (2–3) | Text cleaning, case normalisation | `data/preprocessing.py::TextPreprocessor` |
| Fig. 1 (4–6) | Tokenisation, padding/truncation, attention masks | `data/torch_dataset.py` |
| Fig. 1 (7) | Label encoding | `data/labels.py` (`LABEL2ID`), `preprocess_dataframe` |
| Fig. 1 (8), Fig. 2 (2) | Stratified 70/15/15 split, leakage check | `data/splitting.py::stratified_split` |
| §3.3, Fig. 2 (3.1) | T5 paraphrasing | `augmentation/t5_paraphrase.py` |
| Fig. 2 (3.2) | Back translation EN→pivot→EN | `augmentation/back_translation.py` |
| Fig. 2 (3.3) | Template-based user-story variation | `augmentation/template_variation.py` |
| Fig. 2 (4) | Quality filter: semantic, label, length, readability, duplicates, class relevance | `augmentation/quality_filter.py` |
| Fig. 2 (5–7), Table 9 | Class-aware augmentation to 800 per NFR class, train split only | `augmentation/pipeline.py`, `pipeline.py::augment` |
| §3.4, Eq. 1–2 | D = {(xᵢ, yᵢ)}, Y with C = 8 | `data/labels.py` |
| Table 2 | BERT / DeBERTa / ELECTRA encoders | `models/base/encoder_classifier.py` |
| Table 2 | T5 text-to-text learner + verbaliser scoring for P_T5 | `models/base/t5_classifier.py` |
| Eq. 3–5 | Cross-entropy, fine-tuning objective | `models/base/learner.py::ce_loss`, `training/base_trainer.py` |
| Eq. 6–9 | Per-model probability vectors | `BaseModelTrainer.predict` → `base/<model>/{oof,val,test}.npz` |
| Eq. 10–11 | Sᵢ = [P_BERT ‖ P_DeBERTa ‖ P_T5 ‖ P_ELECTRA] ∈ ℝ^{1×32} | `fusion/stacking.py::build_stacking_matrix`, `models/base/registry.py::MODEL_ORDER` |
| §3.5, D_meta | Level-1 dataset, leakage-free (K-fold cross-fitting) | `training/oof.py`, `pipeline.py::build_meta_features` |
| Table 3 | Majority voting, probability averaging, stacking | `fusion/baselines.py` |
| Eq. 12–13 | g(Sᵢ; θ_g), argmax | `models/meta/hybrid_meta_model.py::forward` |
| §3.6.2, Eq. 14–15 | Row-wise dense transformation H = φ(SW_D + b_D) | `HybridMetaModel.dense` |
| §3.6.3, Eq. 16–20 | Self-attention Q/K/V, A = softmax(QKᵀ/√d), O = AV | `models/meta/attention.py` |
| Abstract, §1 contribution 3 | Confidence-aware intelligent fusion | `models/meta/confidence.py` (features + gate) and the key-side log-confidence bias in `attention.py` |
| §3.6.3.1, Table 5 | Attention interpretation | `explain/attention_analysis.py` |
| Eq. 21 | Flatten → fusion vector gᵢ | `HybridMetaModel.forward` |
| Eq. 22 | f_meta | `HybridMetaModel` |
| §3.6.4, Eq. 23 | Dropout ρ | `HybridMetaModel.classifier[0]` |
| §3.6.5, Eq. 24–27 | FC layers, softmax, argmax | `HybridMetaModel.classifier` |
| §3.6.6, Eq. 28 | Confidence score, review flagging | `forward(..., return_details=True)["confidence"]`, `inference/predictor.py` |
| §3.6.7, Eq. 29 | Temperature scaling fitted on validation | `calibration/temperature_scaling.py`, `pipeline.py::train_meta` |
| §3.6.8, Table 6 | Conflict resolution analysis | `explain/attention_analysis.py::disagreement_analysis` |
| §3.7, Table 7 | Training configuration | `configs/default.yaml` (`base_models.train`, `meta.train`) |
| Table 8, Fig. 3 | Six-stage training procedure | `scripts/01…06`, `pipeline.py` |

## Results

| Paper | Artefact produced | Code |
|---|---|---|
| §4.1, Table 9 | `data/augmented/table9_augmentation.csv` | `pipeline.py::augment` |
| Fig. 4 | `results/fig4_augmentation_study.csv`, `figures/fig4_augmentation_impact.png` | `pipeline.py::augmentation_study`, `scripts/09_augmentation_study.py` |
| §4.2–4.3, Table 10 | `results/table10_models.csv` | `pipeline.py::evaluate` |
| Fig. 5 | `figures/fig5_metric_heatmap.png` | `visualization/plots.py::plot_metric_heatmap` |
| §4.4, Table 11 | `results/table11_per_class.csv` | `evaluation/metrics.py::per_class_report` |
| §4.5, Fig. 6 | `figures/fig6_confusion_matrix.png`, `results/top_confusions.csv` | `plot_confusion_matrix`, `top_confusions` |
| §4.6, Table 12 | `results/table12_ablation.csv`, `figures/ablation_macro_f1.png` | `pipeline.py::run_ablation` |
| §4.7 | Classical / existing-ensemble comparison | `baselines/classical_ml.py`, `results/classical_baselines.csv`, `results/fusion_strategies.csv` |
| (thesis extra) | Bootstrap CIs, McNemar, paired bootstrap Δ | `evaluation/statistics.py`, `results/significance.json` |
| §5 | Backlog-tool integration (Jira webhook, REST) | `api/app.py`, `scripts/11_serve_api.py` |

## Design decisions not fully specified in the paper

These are choices the implementation had to make. Each is configurable.

1. **Level-1 training data.** Table 8 (stage 3) feeds the meta-model with base-model probabilities on *training* samples. Probabilities of a fine-tuned transformer on its own training data are near one-hot, so a meta-model trained on them learns little about real reliability. The default here is K-fold cross-fitting (`stacking_strategy: oof`), which is the standard leakage-free form of stacking (Wolpert, 1992). `holdout` (meta-model trained on validation predictions) is the cheaper alternative.
2. **Augmented samples in cross-fitting.** Variants inherit their source story's `source_id` and always stay in that story's fold, so no paraphrase of a held-out story is ever trained on.
3. **Confidence-aware fusion.** The paper describes weighting base predictions by their confidence. It is implemented as (a) per-model confidence features (max-prob, top-2 margin, normalised negative entropy), (b) a learned gate γₘ ∈ (0, 1), and (c) an additive bias λ·log γₛ on attention scores, so confident models receive more attention. Setting `meta.use_confidence: false` gives plain attention (ablation row).
4. **Model-identity embeddings.** A learned embedding per base model is added to each row of H so that attention can tell the rows apart (`use_model_embedding`).
5. **T5 probabilities.** T5 is fine-tuned text-to-text; its 1×C vector is the softmax over sequence log-likelihoods of the C class verbalisers (`t5_mode: text2text`). `encoder_head` mode is an alternative.
6. **Ablation fairness.** Every ablated meta-model is retrained with the same seeds and gets its own validation-fitted temperature; simple averaging is also temperature-scaled.
