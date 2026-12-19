"""ReqStack: Transformer-based stacking ensemble for Agile FR/NFR requirement classification.

Reference implementation of:
    Tabassum, Bibi, Kumail, Rana. "Improving Agile Software Engineering Practices via
    Automated Functional and Non-Functional Requirements Classification Using Ensemble
    Stacking."

Package layout
--------------
reqstack.data            dataset loading, preprocessing (Fig. 1), stratified splitting
reqstack.augmentation    T5 paraphrasing, back translation, templates, quality filter (Fig. 2)
reqstack.models.base     BERT / DeBERTa / ELECTRA / T5 level-0 learners (Sec. 3.4)
reqstack.models.meta     hybrid meta-model with confidence-aware attention fusion (Sec. 3.6)
reqstack.fusion          stacking-vector construction + voting / averaging baselines (Sec. 3.5)
reqstack.training        base-model fine-tuning, out-of-fold stacking, meta-model training (Sec. 3.7)
reqstack.calibration     temperature scaling and ECE (Sec. 3.6.7)
reqstack.evaluation      metrics, confusion matrices, reports (Sec. 4)
reqstack.baselines       classical TF-IDF machine-learning baselines
reqstack.inference       end-to-end predictor with low-confidence review flagging (Sec. 3.6.6)
reqstack.explain         attention-weight interpretation (Sec. 3.6.3.1)
reqstack.visualization   figures used in the results section
reqstack.api             REST service for backlog-tool integration (Sec. 5, future work)
"""

__version__ = "1.0.0"

from reqstack.data.labels import LABELS, LABEL2ID, ID2LABEL, LABEL_NAMES, NUM_CLASSES  # noqa: F401
