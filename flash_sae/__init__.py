"""Fast training of TopK, BatchTopK and Matryoshka sparse autoencoders."""

from flash_sae.sae import SAE
from flash_sae.trainer import Trainer

__version__ = "0.2.0"
__all__ = ["SAE", "Trainer"]
