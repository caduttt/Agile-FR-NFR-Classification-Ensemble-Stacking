"""Class-aware data augmentation (Sec. 3.3, Fig. 2, Table 9).

Applied to minority NFR classes of the *training* split only.
"""

from reqstack.augmentation.base import Augmenter, CallableAugmenter  # noqa: F401
from reqstack.augmentation.t5_paraphrase import T5Paraphraser  # noqa: F401
from reqstack.augmentation.back_translation import BackTranslator  # noqa: F401
from reqstack.augmentation.template_variation import TemplateVariator  # noqa: F401
from reqstack.augmentation.quality_filter import QualityFilter, FilterConfig  # noqa: F401
from reqstack.augmentation.pipeline import AugmentationPipeline  # noqa: F401
