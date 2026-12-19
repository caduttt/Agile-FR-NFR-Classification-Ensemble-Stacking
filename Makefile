CONFIG ?= configs/default.yaml

.PHONY: install test smoke prepare augment base features meta evaluate ablation classical augstudy all notebooks serve clean

install:      ; pip install -e ".[all]"
test:         ; pytest -q
test-fast:    ; pytest -q -m "not slow"
smoke:        ; bash scripts/run_smoke.sh
prepare:      ; python scripts/01_prepare_data.py --config $(CONFIG)
augment:      ; python scripts/02_augment_data.py --config $(CONFIG)
base:         ; python scripts/03_train_base_models.py --config $(CONFIG)
features:     ; python scripts/04_build_meta_features.py --config $(CONFIG)
meta:         ; python scripts/05_train_meta_model.py --config $(CONFIG)
evaluate:     ; python scripts/06_evaluate.py --config $(CONFIG)
ablation:     ; python scripts/07_ablation_study.py --config $(CONFIG)
classical:    ; python scripts/08_classical_baselines.py --config $(CONFIG)
augstudy:     ; python scripts/09_augmentation_study.py --config $(CONFIG)
all:          ; bash scripts/run_pipeline.sh $(CONFIG)
notebooks:    ; cd notebooks && for nb in 0*.ipynb; do jupyter nbconvert --to notebook --execute --inplace $$nb; done
serve:        ; python scripts/11_serve_api.py --run outputs/run_default
clean:        ; rm -rf outputs/run_smoke data/smoke .pytest_cache
