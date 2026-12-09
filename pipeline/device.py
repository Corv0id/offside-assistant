import logging

import torch

logger = logging.getLogger(__name__)


def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    logger.warning(
        "MPS NOT AVAILABLE: falling back to CPU. Inference will be much slower."
    )
    return "cpu"
