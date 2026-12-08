"""Pure-PyTorch PP-OCRv6 recognition network components (Apache-2.0, vendored from Kraken 7.1.1)."""

from .backbone import NET_CONFIG_REC, PPLCNetV4, PPOCRv6Variant
from .heads import CTCHead
from .necks import Im2Seq, LightSVTRNeck, ReshapeNeck, build_neck
from .network import MODEL_VARIANTS, PPOCRv6Recognizer, WIDTH_SUBSAMPLING, build_recognizer
from .nrtr import NRTRHead

__all__ = [
    "CTCHead",
    "Im2Seq",
    "LightSVTRNeck",
    "MODEL_VARIANTS",
    "NET_CONFIG_REC",
    "NRTRHead",
    "PPLCNetV4",
    "PPOCRv6Recognizer",
    "PPOCRv6Variant",
    "ReshapeNeck",
    "WIDTH_SUBSAMPLING",
    "build_neck",
    "build_recognizer",
]
