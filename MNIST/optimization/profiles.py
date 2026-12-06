"""Data and calibration profiles for MNIST training."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import random

from torch.utils.data import Dataset, Subset

if __package__ == "optimization":
    import mnist_model as mnist
else:
    from .. import mnist_model as mnist


@dataclass(frozen=True)
class TrainingProfile:
    train_size: int
    epochs: int
    reference_path: Path


RESEARCH = TrainingProfile(mnist.TRAIN_SIZE, 8, mnist.BASE_DIR / "results" / "reference_metrics.json")
SMOKE = TrainingProfile(5_000, 2, mnist.BASE_DIR / "results" / "smoke" / "reference_metrics.json")
PROFILES = {"research": RESEARCH, "smoke": SMOKE}
SMOKE_SUBSET_VERSION = "sorted-random-sample-v1"


def smoke_training_subset(training_set: Dataset) -> Subset:
    """Draw from the fixed research training split, keeping validation independent."""
    indices = sorted(random.Random(mnist.SPLIT_SEED).sample(range(len(training_set)), SMOKE.train_size))
    return Subset(training_set, indices)


@lru_cache(maxsize=1)
def load_smoke_data() -> tuple[Subset, Subset]:
    training, validation = mnist.load_data()
    return smoke_training_subset(training), validation
