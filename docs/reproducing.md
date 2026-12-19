# Reproducing the paper

## 1. Get the data

The corpus is from Alhaizaey & Al-Mashari, *Automated classification and identification of non-functional requirements in agile-based requirements using pre-trained language models*, IEEE Access 13 (2025), doi:10.1109/ACCESS.2025.3570359. Obtain it from the authors' published materials and save it as:

```
data/raw/agile_user_stories.csv
```

Any CSV / TSV / XLSX / JSON(L) works. The loader auto-detects the text column (`text`, `user_story`, `requirement`, …) and the label column (`label`, `class`, `category`, …), and maps label spellings (`F`, `security`, `Performance Efficiency`, …) to `FR, CM, MN, SE, PE, PO, RL, US`. Override with `--set data.text_col=... data.label_col=...` if needed.

## 2. Environment

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"           # or: pip install -r requirements.txt
```

A GPU with ≥ 16 GB is recommended for the base models (T5-base and DeBERTa-v3-base are the heaviest). For a Colab T4, use `configs/experiments/colab_t4.yaml`.

## 3. Run

```bash
bash scripts/run_pipeline.sh                # everything, in order
# or stage by stage:
python scripts/01_prepare_data.py
python scripts/02_augment_data.py
python scripts/03_train_base_models.py      # --models deberta  to train one model per job
python scripts/04_build_meta_features.py
python scripts/05_train_meta_model.py
python scripts/06_evaluate.py
python scripts/07_ablation_study.py
python scripts/08_classical_baselines.py
python scripts/09_augmentation_study.py
```

Results land in `outputs/run_default/results/` (CSV tables, `REPORT.md`, `significance.json`) and figures in `outputs/run_default/figures/`.

## 4. Compute budget (rough, single A100)

| Stage | Runs | Time |
|---|---|---|
| Augmentation (paraphrase + back translation) | ~3 k candidates per class | 20–40 min |
| Base models, `oof` with K = 5 | 4 models × 6 runs | 4–7 h |
| Base models, `holdout` | 4 models × 1 run | 45–75 min |
| Meta-model + ablation (3 seeds) | 10 settings × 3 | < 5 min |

## 5. Expected deviation from the paper

Fine-tuning is stochastic, and the paper does not report every hyper-parameter or how the level-1 data was produced (see `paper_to_code.md`, "Design decisions"). Expect numbers in the neighbourhood of Table 10 rather than identical to three decimals. For thesis reporting, run `ablation.seeds: [42, 43, 44, 45, 46]` and report mean ± std together with the bootstrap intervals in `significance.json`.

## 6. Smoke test (no GPU, no data, no internet)

```bash
bash scripts/run_smoke.sh      # synthetic corpus + tiny random backbones, ~4 min on 2 CPU cores
pytest -q                      # 58 tests
```
