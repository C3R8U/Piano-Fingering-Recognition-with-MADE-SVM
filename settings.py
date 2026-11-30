"""Default search parameters, run profiles, and public input locations."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MadeSettings:
    """Parameters for adaptive mutation and crossover."""

    scale_min: float = 0.4
    scale_max: float = 1.0
    crossover_initial: float = 0.5
    crossover_learning_rate: float = 0.5
    crossover_noise_sd: float = 0.05
    dispersion_target: float = 0.10
    dispersion_weight: float = 0.10
    entropy_weight: float = 0.10
    probability_floor: float = 0.10
    reward_window: int = 5


@dataclass(frozen=True)
class DeSettings:
    """Fixed scale and crossover settings for DE/rand/1/bin."""

    population_size: int = 100
    scale: float = 0.5
    crossover: float = 0.9


@dataclass(frozen=True)
class ShadeSettings:
    """Population size, external archive, and parameter memories."""

    population_size: int
    min_population_size: int
    memory_size: int
    elite_fraction: float
    archive_multiplier: float
    initial_memory: float = 0.5
    scale_noise: float = 0.1
    crossover_noise_sd: float = 0.1


@dataclass(frozen=True)
class SvmSettings:
    """Run profile for grouped RBF-SVM model selection."""

    # Keep the log-space bounds in C, gamma order.
    bounds: tuple[tuple[float, float], ...] = ((-5.0, 15.0), (-15.0, 3.0))
    population_size: int = 50
    generations: int = 100
    folds: int = 5
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    window_seconds: float = 0.24
    variance_retained: float = 0.95
    validation_tie_limit: int = 16
    review_margin_quantile: float = 0.10

    @property
    def evaluation_budget(self) -> int:
        # The initial population consumes one batch of evaluations.
        return self.population_size * (self.generations + 1)

    @property
    def runs(self) -> int:
        return len(self.seeds)


@dataclass(frozen=True)
class CecSettings:
    """Run profile for the 10-dimensional continuous benchmark."""

    dimension: int = 10
    coordinate_bounds: tuple[float, float] = (-100.0, 100.0)
    functions: tuple[int, ...] = tuple(range(1, 13))
    evaluation_budget: int = 100_000
    made_population_size: int = 50
    seeds: tuple[int, ...] = tuple(range(30))

    @property
    def generations(self) -> int:
        return (self.evaluation_budget - self.made_population_size) // self.made_population_size

    @property
    def bounds(self) -> tuple[tuple[float, float], ...]:
        return (self.coordinate_bounds,) * self.dimension

    @property
    def runs(self) -> int:
        return len(self.seeds)


@dataclass(frozen=True)
class ReferenceHardware:
    """Workstation resource profile. The NumPy and SVC paths run on CPU."""

    cpu: str = "Intel Xeon Platinum 8255C"
    gpu: str = "NVIDIA GeForce RTX 3080"
    memory_gb: int = 32
    python_version: str = "3.12"


MADE = MadeSettings()
DE = DeSettings()
SHADE = ShadeSettings(100, 100, 100, 0.20, 1.0)
LSHADE = ShadeSettings(180, 4, 6, 0.11, 2.6)
SVM = SvmSettings()
CEC = CecSettings()
REFERENCE_HARDWARE = ReferenceHardware()

# Pin the public pose and note inputs to a stable release.
PIANOVAM_REVISION = "1f039ab9d6128626bff708faad6472d220b50eaa"
PIANOVAM_PROJECT_URL = "https://huggingface.co/datasets/PianoVAM/PianoVAM_v1"
PIANOVAM_URL = f"{PIANOVAM_PROJECT_URL}/tree/{PIANOVAM_REVISION}"
PIANOVAM_RESOLVE_URL = f"{PIANOVAM_PROJECT_URL}/resolve/{PIANOVAM_REVISION}"
PIANOMOTION10M_URL = "https://zenodo.org/records/13297386"
CEC_PROJECT_URL = "https://github.com/P-N-Suganthan/2022-SO-BO"
CEC_ARCHIVE_URL = f"{CEC_PROJECT_URL}/raw/refs/heads/main/Python-CEC2022.zip"
