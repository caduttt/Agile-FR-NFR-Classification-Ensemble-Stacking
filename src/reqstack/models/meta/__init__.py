"""Level-1 learner: hybrid meta-model with confidence-aware attention fusion (Sec. 3.6)."""

from reqstack.models.meta.confidence import ConfidenceEncoder, confidence_features  # noqa: F401
from reqstack.models.meta.attention import ConfidenceAwareSelfAttention  # noqa: F401
from reqstack.models.meta.hybrid_meta_model import HybridMetaModel, MetaModelConfig  # noqa: F401
