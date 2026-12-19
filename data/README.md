# Data

```
data/
  raw/          put the original corpus here: agile_user_stories.csv (not committed)
  processed/    train.csv / val.csv / test.csv, dataset_stats.json      (stage 1)
  augmented/    train_aug.csv, table9_augmentation.csv                  (stage 2)
  sample/       sample_user_stories.csv - 40 synthetic examples for quick tests
  smoke/        artefacts of the synthetic smoke config
```

The paper's dataset (10,006 user stories; Alhaizaey & Al-Mashari, IEEE Access 2025) is not redistributed here. See `docs/reproducing.md`.

Expected columns: one text column and one label column. Labels may be codes (`FR`, `SE`, …) or names (`Security`, `Performance Efficiency`, …).

`train_aug.csv` adds three columns:

| column | meaning |
|---|---|
| `source_id` | row id of the original story the sample was derived from |
| `is_augmented` | `True` for generated samples |
| `aug_method` | `original`, `t5_paraphrase`, `back_translation` or `template_variation` |
