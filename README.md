<div align="center">

# 🧠 Improving Agile Software Engineering Practices via Automated Functional and Non-Functional Requirements Classification Using Ensemble Stacking

### A Transformer-Based Stacking Ensemble with Confidence-Aware Intelligent Fusion for Agile User Stories

**Sidra Tabassum**<sup>1</sup> · **Nazia Bibi**<sup>1†</sup> · **Ali Kumail**<sup>2†</sup> · **Tauseef Rana**<sup>3†</sup>

<sup>1</sup> Department of Computer Software Engineering, National University of Sciences and Technology (NUST), Islamabad, Pakistan<br>
<sup>2</sup> Department of Computer Science, Bahria University, Islamabad, Pakistan<br>
<sup>3</sup> Department of Information Systems, College of Computer Science and IT, King Faisal University, Al-Hasa, Saudi Arabia<br>
<sub>† These authors contributed equally to this work.</sub>

<br>

[![CI](https://github.com/caduttt/Agile-FR-NFR-Classification-Ensemble-Stacking/actions/workflows/ci.yml/badge.svg)](https://github.com/caduttt/Agile-FR-NFR-Classification-Ensemble-Stacking/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-BERT%20%7C%20DeBERTa%20%7C%20T5%20%7C%20ELECTRA-FFD21E)
![scikit-learn](https://img.shields.io/badge/scikit--learn-baselines-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

![Accuracy](https://img.shields.io/badge/Accuracy-95.8%25-2ea44f)
![Macro--F1](https://img.shields.io/badge/Macro--F1-0.920-2ea44f)
![ROC--AUC](https://img.shields.io/badge/ROC--AUC-0.985-2ea44f)
![ECE](https://img.shields.io/badge/ECE-0.018-2ea44f)
![Tests](https://img.shields.io/badge/tests-58%20passing-brightgreen)
![Notebooks](https://img.shields.io/badge/notebooks-8-F37626?logo=jupyter&logoColor=white)

[📖 Overview](#-overview) •
[🏗️ Architecture](#%EF%B8%8F-framework-architecture) •
[📊 Results](#-results) •
[🚀 Quick Start](#-quick-start) •
[📓 Notebooks](#-notebooks) •
[🗂️ Dataset](#%EF%B8%8F-dataset) •
[📝 Citation](#-citation)

</div>

---

## 📖 Overview

In Agile development, requirements are written as **user stories** in natural language. Sorting hundreds of them by hand into **Functional Requirements (FRs)** and **Non-Functional Requirements (NFRs)** is slow and error-prone. NFRs are especially hard because quality concerns hide inside feature-oriented wording.

This repository is the complete implementation of a **Transformer-Based Stacking Ensemble Framework** that classifies user stories into **8 classes**:

| Code | Class | Code | Class |
|:---:|---|:---:|---|
| 🟦 **FR** | Functional Requirement | 🟥 **SE** | Security |
| 🟩 **US** | Usability | 🟧 **PE** | Performance Efficiency |
| 🟨 **CM** | Compatibility | 🟪 **PO** | Portability |
| 🟫 **RL** | Reliability | ⬜ **MN** | Maintainability |

The seven NFR classes follow the **ISO/IEC 25010** quality model.

**How it works**

1. 🤖 **Four base learners**, BERT, DeBERTa, T5 and ELECTRA, each read a user story and output a probability distribution over the 8 classes.
2. 🔗 **Stacking:** the four distributions are concatenated into one 1×32 vector.
3. 🎯 **Hybrid meta-model with confidence-aware intelligent fusion:** dense layers, self-attention across the base models, dropout and fully connected layers combine the vector. Base models that are confident on a given story receive more weight.
4. 🌡️ **Temperature-scaled softmax** returns the final class with a calibrated confidence score. Low-confidence stories are flagged for analyst review.

---

## ✨ Key Contributions

| | Contribution | Where in code |
|:---:|---|---|
| 🧬 | **Class-aware data augmentation**: T5 paraphrasing, back translation and template-based user-story variation, with a six-check quality filter. Applied to minority NFR classes in the training set only. | [`src/reqstack/augmentation/`](src/reqstack/augmentation) |
| 🏛️ | **Transformer stacking ensemble** with BERT, DeBERTa, T5 and ELECTRA as level-0 learners | [`src/reqstack/models/base/`](src/reqstack/models/base) |
| 🎯 | **Confidence-aware intelligent fusion**: a hybrid meta-model with dense transformation, self-attention, dropout, fully connected layers and temperature scaling | [`src/reqstack/models/meta/`](src/reqstack/models/meta) |
| 🛡️ | **Leakage-free stacking**: K-fold out-of-fold predictions, with augmented samples kept in the same fold as their source story | [`src/reqstack/training/oof.py`](src/reqstack/training/oof.py) |
| 🔍 | **Interpretable fusion**: attention matrices show which base model the ensemble trusts for each requirement | [`src/reqstack/explain/`](src/reqstack/explain) |

---

## 🏗️ Framework Architecture

```mermaid
flowchart TB
    A["📝 Agile user story"] --> P["🧹 Preprocessing<br/>clean · normalise · tokenise"]
    P --> B1["🟦 BERT"]
    P --> B2["🟧 DeBERTa"]
    P --> B3["🟩 T5"]
    P --> B4["🟨 ELECTRA"]
    B1 & B2 & B3 & B4 -->|"P_m ∈ ℝ¹ˣ⁸"| S["🔗 Concatenate<br/>S ∈ ℝ¹ˣ³²"]
    S --> D["Dense layer<br/>(Eq. 14)"]
    D --> AT["🎯 Confidence-aware<br/>self-attention (Eqs. 16–20)"]
    AT --> DR["Dropout<br/>(Eq. 23)"]
    DR --> FC["Fully connected<br/>(Eq. 24)"]
    FC --> SM["🌡️ Softmax(z / T)<br/>(Eqs. 25, 29)"]
    SM --> O["✅ Class + confidence<br/>⚠️ low confidence → analyst review"]
```

<details>
<summary><b>🔎 Inside the hybrid meta-model</b></summary>

| Step | Operation | Equation |
|---|---|---|
| 1 | Reshape the stacking vector into a 4 × 8 matrix, one row per base model | (10)–(11) |
| 2 | Row-wise dense transformation `H = φ(S·W_D + b_D)`, plus a learned model-identity embedding | (14)–(15) |
| 3 | Confidence features per model (max probability, top-2 margin, normalised entropy) feed a learned reliability gate γ | contribution 3 |
| 4 | Multi-head self-attention `A = softmax(QKᵀ/√d + λ·log γ)`: confident models receive more attention | (16)–(20) |
| 5 | Residual connection + LayerNorm, then flatten to the fusion vector `g ∈ ℝ¹ˣ⁴ᵈ` | (21) |
| 6 | Dropout ρ, then fully connected layers 128 → 64 → 8 | (23)–(24) |
| 7 | Softmax with temperature T, fitted on the validation set | (25), (29) |
| 8 | Prediction `ŷ = argmax`, confidence `Conf = max p` | (27)–(28) |

</details>

---

## 📊 Results

Results reported in the paper, on the held-out test set:

| Model | Accuracy | Macro-F1 | Weighted-F1 | ROC-AUC | Log Loss ↓ | ECE ↓ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| BERT | 0.933 | 0.879 | 0.932 | 0.969 | 0.251 | 0.062 |
| DeBERTa | 0.941 | 0.897 | 0.941 | 0.975 | 0.219 | 0.055 |
| T5 | 0.923 | 0.861 | 0.922 | 0.957 | 0.297 | 0.074 |
| ELECTRA | 0.936 | 0.889 | 0.935 | 0.972 | 0.236 | 0.059 |
| 🏆 **Proposed Ensemble** | **0.958** | **0.920** | **0.958** | **0.985** | **0.145** | **0.018** |

<details>
<summary><b>🎯 Class-wise performance of the proposed ensemble</b></summary>

| Class | Support | Precision | Recall | F1-score |
|---|:---:|:---:|:---:|:---:|
| FR | 968 | 0.986 | 0.976 | 0.981 |
| CM | 72 | 0.880 | 0.917 | 0.898 |
| MN | 57 | 0.911 | 0.895 | 0.903 |
| SE | 105 | 0.943 | 0.943 | 0.943 |
| PE | 59 | 0.900 | 0.915 | 0.908 |
| PO | 57 | 0.881 | 0.912 | 0.897 |
| RL | 65 | 0.882 | 0.923 | 0.902 |
| US | 117 | 0.924 | 0.940 | 0.932 |

</details>

<details>
<summary><b>🧪 Ablation study</b></summary>

| Setting | Accuracy | Macro-F1 | Log Loss | ECE | Δ Macro-F1 |
|---|:---:|:---:|:---:|:---:|:---:|
| ✅ Full proposed ensemble | 0.958 | 0.920 | 0.145 | 0.018 | 0.000 |
| Without BERT | 0.953 | 0.911 | 0.164 | 0.024 | −0.009 |
| Without DeBERTa | 0.948 | 0.903 | 0.183 | 0.029 | −0.017 |
| Without T5 | 0.954 | 0.913 | 0.158 | 0.023 | −0.007 |
| Without ELECTRA | 0.951 | 0.908 | 0.171 | 0.026 | −0.012 |
| Without self-attention layer | 0.949 | 0.904 | 0.189 | 0.030 | −0.016 |
| Without augmentation | 0.943 | 0.887 | 0.214 | 0.026 | −0.033 |
| Simple average fusion | 0.946 | 0.895 | 0.207 | 0.035 | −0.025 |

</details>

<details>
<summary><b>🧬 Training set before and after augmentation</b></summary>

| Label | Original | Generated (valid) | Final |
|---|:---:|:---:|:---:|
| FR | 4520 | 0 | 4520 |
| CM | 337 | 463 | 800 |
| MN | 265 | 535 | 800 |
| SE | 491 | 309 | 800 |
| PE | 277 | 523 | 800 |
| PO | 267 | 533 | 800 |
| RL | 302 | 498 | 800 |
| US | 546 | 254 | 800 |
| **Total** | **7005** | **3115** | **10120** |

Validation and test sets are never augmented.

</details>

---

## 🚀 Quick Start

### 1️⃣ Install

```bash
git clone https://github.com/caduttt/Agile-FR-NFR-Classification-Ensemble-Stacking.git
cd Agile-FR-NFR-Classification-Ensemble-Stacking
pip install -e ".[all]"
```

### 2️⃣ Check that everything works (no GPU, no data, no internet)

```bash
bash scripts/run_smoke.sh     # whole pipeline on a synthetic corpus with tiny models, ~4 min on CPU
pytest -q                     # 58 tests
```

### 3️⃣ Reproduce the paper

Put the dataset at `data/raw/agile_user_stories.csv` (see [🗂️ Dataset](#%EF%B8%8F-dataset)), then:

```bash
bash scripts/run_pipeline.sh                                               # all stages, GPU
python scripts/run_all.py --config configs/experiments/colab_t4.yaml       # single 16 GB GPU / Colab
```

### 4️⃣ Classify your own user stories

```bash
python scripts/10_predict.py --run outputs/run_default \
    --text "As a patient, I want my records encrypted so that my data stays private."

python scripts/10_predict.py --run outputs/run_default --input backlog.csv   # adds label, confidence, needs_review
```

```python
from reqstack.inference import ReqStackPredictor

predictor = ReqStackPredictor.from_run_dir("outputs/run_default", review_threshold=0.6)
predictor.predict_one("As a user, I want the dashboard to load in under two seconds.")
# → label='PE' (Performance Efficiency), category='NFR', confidence=0.97, needs_review=False
```

### 5️⃣ Serve it as an API 🌐

```bash
python scripts/11_serve_api.py --run outputs/run_default --port 8000
curl -X POST localhost:8000/classify -H "Content-Type: application/json" \
     -d '{"text": "As a user, I want two-factor authentication on login."}'
```

Endpoints: `GET /health` · `POST /classify` · `POST /classify/batch` · `POST /webhooks/jira` (suggests a label for a Jira issue).

---

## 🔁 Experimental Pipeline

| Stage | Script | Paper section | Output |
|:---:|---|---|---|
| 1️⃣ | `01_prepare_data.py` | §3.1–3.2, Fig. 1 | Cleaned data, stratified 70 / 15 / 15 split |
| 2️⃣ | `02_augment_data.py` | §3.3, Fig. 2, Table 9 | Augmented training set |
| 3️⃣ | `03_train_base_models.py` | §3.4, Table 2, Table 7 | Fine-tuned BERT, DeBERTa, T5, ELECTRA + probabilities |
| 4️⃣ | `04_build_meta_features.py` | §3.5, Eqs. 10–11 | Stacking vectors S ∈ ℝᴺˣ³² |
| 5️⃣ | `05_train_meta_model.py` | §3.6, Eq. 29 | Hybrid meta-model + fitted temperature |
| 6️⃣ | `06_evaluate.py` | §4.2–4.5 | Tables 10–11, Figs. 5–6, significance tests |
| 7️⃣ | `07_ablation_study.py` | §4.6, Table 12 | Ablation table and chart |
| 8️⃣ | `08_classical_baselines.py` | §2.2, §4 | TF-IDF + LR / SVM / NB / RF / DT / kNN baselines |
| 9️⃣ | `09_augmentation_study.py` | §4.1, Fig. 4 | Impact of each augmentation method |

Every stage reads one YAML config and accepts overrides:

```bash
python scripts/05_train_meta_model.py --set meta.dropout=0.4 meta.num_heads=2 meta.use_confidence=false
```

---

## 📓 Notebooks

The notebooks are saved with outputs, so they read like a report. Each one runs on Google Colab.

| | Notebook | What's inside |
|:---:|---|---|
| 🔍 | [01 · Exploratory Data Analysis](notebooks/01_Exploratory_Data_Analysis.ipynb) | Class balance, story structure, discriminative terms, overlap between NFR classes |
| 🧹 | [02 · Preprocessing & Augmentation](notebooks/02_Preprocessing_and_Augmentation.ipynb) | Fig. 1 stages, three augmenters, quality-filter decisions, Table 9, leakage check |
| 🤖 | [03 · Base Transformer Fine-Tuning](notebooks/03_Base_Transformer_FineTuning.ipynb) | One learner step by step, T5 as a classifier, cross-fitting all four |
| 🔗 | [04 · Stacking & Hybrid Meta-Model](notebooks/04_Stacking_and_Hybrid_Meta_Model.ipynb) | Stacking vector, architecture, confidence gates, attention, fusion comparison |
| 🌡️ | [05 · Calibration & Evaluation](notebooks/05_Calibration_and_Evaluation.ipynb) | Temperature scaling, reliability diagram, Tables 10–11, Figs. 5–6 |
| 🧪 | [06 · Ablation Study](notebooks/06_Ablation_Study.ipynb) | Table 12, hyper-parameter sensitivity |
| 📐 | [07 · Classical ML Baselines](notebooks/07_Classical_ML_Baselines.ipynb) | TF-IDF models vs. transformers |
| 💡 | [08 · Interpretability & Inference](notebooks/08_Interpretability_and_Inference.ipynb) | Attention by class, conflict resolution, review-threshold sweep, predicting new stories |

> ℹ️ The saved outputs come from the offline smoke configuration (synthetic data, tiny models). Set `CONFIG = "configs/default.yaml"` in the first cell to run on the real dataset.

---

## 🗂️ Dataset

The experiments use the agile user-story corpus of **Alhaizaey & Al-Mashari (IEEE Access, 2025)**: 10,006 user stories with no missing values or duplicates, labelled FR or one of seven ISO/IEC 25010 NFR categories.

| Class | Instances | % |
|---|:---:|:---:|
| FR | 6,457 | 64.53 |
| US | 780 | 7.80 |
| SE | 701 | 7.01 |
| CM | 481 | 4.81 |
| RL | 432 | 4.32 |
| PE | 395 | 3.95 |
| PO | 381 | 3.81 |
| MN | 379 | 3.79 |

The dataset is not redistributed in this repository. Obtain it from the original authors and save it as `data/raw/agile_user_stories.csv`. The loader detects the text and label columns automatically. See [`docs/reproducing.md`](docs/reproducing.md).

---

## 📈 Example Output

These figures come from the **offline smoke run** (synthetic data, tiny models). They show the plots that the evaluation stage produces; they are **not** the paper's results.

| Metric heatmap (Fig. 5 format) | Confusion matrix (Fig. 6 format) |
|:---:|:---:|
| <img src="docs/figures/fig5_metric_heatmap.png" width="420"> | <img src="docs/figures/fig6_confusion_matrix.png" width="380"> |
| **Attention between base models** | **Reliability diagram** |
| <img src="docs/figures/attention_matrix.png" width="340"> | <img src="docs/figures/reliability_diagram.png" width="360"> |

---

## 📁 Repository Structure

```
📦 Agile-FR-NFR-Classification-Ensemble-Stacking
├── ⚙️  configs/              default.yaml (paper) · smoke.yaml (CPU/offline) · experiments/
├── 🧩 src/reqstack/
│   ├── data/                 labels · loader · preprocessing · splitting · datasets
│   ├── augmentation/         T5 paraphrase · back translation · templates · quality filter
│   ├── models/base/          BERT · DeBERTa · ELECTRA · T5 learners
│   ├── models/meta/          confidence gate · attention · hybrid meta-model
│   ├── fusion/               stacking · voting · averaging · LR stacking
│   ├── training/             base trainer · out-of-fold stacking · meta trainer
│   ├── calibration/          temperature scaling · ECE
│   ├── evaluation/           metrics · bootstrap CIs · McNemar test
│   ├── baselines/            classical TF-IDF models
│   ├── explain/              attention & disagreement analysis
│   ├── inference/            predictor with review flagging
│   ├── visualization/        result figures
│   └── api/                  FastAPI service + Jira webhook
├── 🖥️  scripts/              stages 01–11 · run_all.py · run_pipeline.sh · run_smoke.sh
├── 📓 notebooks/             01–08
├── 🧪 tests/                 58 unit and integration tests
└── 📚 docs/                  architecture · paper_to_code · reproducing
```

📌 [`docs/paper_to_code.md`](docs/paper_to_code.md) maps every equation, table and figure in the paper to its code.

---

## 🔬 Implementation Notes

The paper leaves a few details open. The choices made here are documented in [`docs/paper_to_code.md`](docs/paper_to_code.md), and each is configurable:

- 🛡️ The meta-model learns from **out-of-fold** base-model predictions (standard stacked generalisation), not from predictions on the base models' own training data.
- 🧬 Augmented samples always stay in the **same fold** as their source story.
- 🎯 Confidence-aware fusion is a learned per-model **reliability gate** that biases the attention scores.
- 🟩 T5's class probabilities come from **scoring each class name** with the fine-tuned text-to-text model.

---

## 🛣️ Future Work

- 🌍 Evaluate on larger and more varied Agile datasets (healthcare, finance, education, e-commerce, defence, safety-critical systems)
- 🔌 Real-time classification inside Jira, Azure DevOps, Trello and GitLab. The REST API and Jira webhook here are a first step.
- 🏷️ Multi-label classification for user stories that carry more than one quality concern
- 🔄 Continuous adaptation and richer explainability for a human-centred requirements assistant

---

## 📝 Citation

If you use this code or build on this work, please cite:

```bibtex
@misc{tabassum2026agile,
  title  = {Improving Agile Software Engineering Practices via Automated Functional and
            Non-Functional Requirements Classification Using Ensemble Stacking},
  author = {Tabassum, Sidra and Bibi, Nazia and Kumail, Ali and Rana, Tauseef},
  year   = {2026},
  howpublished = {\url{https://github.com/caduttt/Agile-FR-NFR-Classification-Ensemble-Stacking}}
}
```

---

## 🙏 Acknowledgements

- Dataset: Alhaizaey & Al-Mashari, *Automated classification and identification of non-functional requirements in agile-based requirements using pre-trained language models*, IEEE Access 13 (2025).
- Pre-trained models from [🤗 Hugging Face Transformers](https://github.com/huggingface/transformers): BERT, DeBERTa-v3, ELECTRA and T5.

## 📄 License

Released under the [MIT License](LICENSE).

<div align="center">

⭐ **If this repository helps your research, please give it a star!** ⭐

</div>
