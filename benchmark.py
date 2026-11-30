"""Entropy-regularized MADE and differential-evolution comparators."""
from collections import deque
from dataclasses import dataclass
from math import exp

import numpy as np

from settings import DE, LSHADE, MADE, SHADE, SVM


@dataclass(frozen=True)
class OptimizationResult:
    parameters: np.ndarray
    fitness: float
    evaluations: int
    checkpoints: dict


def strategy_probability(population, width, history):
    """Minimize the entropy-penalized strategy loss over bounded probabilities."""
    center = population.mean(axis=0)
    dispersion = np.linalg.norm(population - center, axis=1).mean() / np.linalg.norm(width)
    if history:
        totals = np.sum(np.stack(history), axis=0)
        reward = np.divide(totals[0], totals[1], out=np.zeros(2), where=totals[1] > 0)
    else:
        reward = np.zeros(2)
    shortfall = max(0.0, MADE.dispersion_target - dispersion)
    payoff = reward[0] - reward[1] + MADE.dispersion_weight * shortfall
    # The stationary point solves entropy_weight * log(p / (1 - p)) = payoff.
    # Guard the exponential before projecting the probability onto its interval.
    unconstrained = 1.0 / (1.0 + exp(-float(np.clip(payoff / MADE.entropy_weight, -60, 60))))
    return float(np.clip(unconstrained, MADE.probability_floor, 1.0 - MADE.probability_floor))


def _donors(rng, targets, size):
    """Draw three distinct donor indices, excluding each corresponding target."""
    first = rng.integers(size - 1, size=len(targets))
    first += first >= targets
    second = rng.integers(size - 2, size=len(targets))
    second += second >= np.minimum(targets, first)
    second += second >= np.maximum(targets, first)
    excluded = np.sort(np.column_stack((targets, first, second)), axis=1)
    third = rng.integers(size - 3, size=len(targets))
    for missing in excluded.T:
        third += third >= missing
    return first, second, third


def _midpoint_repair(trials, parents, lower, upper):
    repaired = np.where(trials < lower, (lower + parents) / 2, trials)
    return np.where(repaired > upper, (upper + parents) / 2, repaired)


class _ShadeMemory:
    def __init__(self, dimensions, variant):
        self.linear_reduction = variant == "L-SHADE"
        self.settings = LSHADE if self.linear_reduction else SHADE
        self.scaling = np.full(self.settings.memory_size, self.settings.initial_memory)
        self.crossover = np.full(self.settings.memory_size, self.settings.initial_memory)
        self.index = 0
        self.archive = np.empty((0, dimensions))

    def sample(self, rng, targets, population, fitness):
        """Draw parameters from the memory and select two distinct difference donors."""
        size = len(population)
        slots = rng.integers(len(self.scaling), size=len(targets))
        scaling = self.scaling[slots] + self.settings.scale_noise * rng.standard_cauchy(len(targets))
        while np.any(scaling <= 0):
            invalid = scaling <= 0
            scaling[invalid] = self.scaling[slots[invalid]] + self.settings.scale_noise * rng.standard_cauchy(
                len(slots[invalid])
            )
        scaling = np.minimum(scaling, 1.0)
        crossover = np.clip(rng.normal(self.crossover[slots], self.settings.crossover_noise_sd), 0.0, 1.0)
        if self.linear_reduction:
            elite_counts = np.full(len(targets), max(2, round(self.settings.elite_fraction * size)))
        else:
            fractions = rng.uniform(2 / size, self.settings.elite_fraction, len(targets))
            elite_counts = np.maximum(2, np.ceil(fractions * size))
        ranked = np.argsort(fitness, kind="stable")
        elite = ranked[(rng.random(len(targets)) * elite_counts).astype(int)]
        first, _, _ = _donors(rng, targets, size)
        pool = np.concatenate((population, self.archive), axis=0)
        second = rng.integers(len(pool) - 2, size=len(targets))
        second += second >= np.minimum(targets, first)
        second += second >= np.maximum(targets, first)
        parents = population[targets]
        mutant = parents + scaling[:, None] * (population[elite] - parents + population[first] - pool[second])
        return mutant, scaling, crossover

    def update(self, rng, parents, scaling, crossover, gains, population_size):
        """Weight successful parameters by their gains and archive displaced parents."""
        success = gains > 0
        if np.any(success):
            weights = gains[success] / gains[success].sum()
            factors = scaling[success]
            cross = crossover[success]
            self.scaling[self.index] = (weights @ (factors * factors)) / (weights @ factors)
            if self.linear_reduction:
                cross_sum = weights @ cross
                self.crossover[self.index] = (weights @ (cross * cross)) / cross_sum if cross_sum else 0.0
            else:
                self.crossover[self.index] = weights @ cross
            self.index = (self.index + 1) % len(self.scaling)
            self.archive = np.concatenate((self.archive, parents[success]), axis=0)
        capacity = round(self.settings.archive_multiplier * population_size)
        if len(self.archive) > capacity:
            self.archive = self.archive[rng.choice(len(self.archive), capacity, replace=False)]


def optimize(
    objective,
    bounds,
    *,
    seed=0,
    population_size=SVM.population_size,
    generations=SVM.generations,
    budget=None,
    variant="MADE",
    batched=False,
    milestones=(),
    repair=None,
):
    """Minimize a scalar objective or use batched rows with one value per row.

    The caller supplies the population and generation count for the experiment.
    A budget takes precedence when present and allows a partial final generation.
    Ties are accepted and never counted as improvements.
    """
    bounds = np.asarray(bounds, dtype=float)
    if bounds.ndim != 2 or bounds.shape[1] != 2 or len(bounds) == 0:
        raise ValueError("bounds must contain a (lower, upper) pair per dimension")
    lower, upper = bounds.T
    if not np.all(np.isfinite(bounds)) or np.any(upper <= lower):
        raise ValueError("bounds must be finite with lower < upper")
    variants = {"MADE", "DE", "PF", "HI", "MS", "NoJoint", "SHADE", "L-SHADE"}
    if variant not in variants or population_size < 4 or generations < 0:
        raise ValueError("unknown variant, population below four, or negative generations")
    if repair is None:
        repair = "clip" if variant in {"MADE", "NoJoint"} else "midpoint"
    if repair not in {"clip", "midpoint"}:
        raise ValueError("repair must be 'clip' or 'midpoint'")
    if variant == "SHADE" and population_size < 10:
        raise ValueError("SHADE requires at least ten members for U(2/N, 0.2)")
    if budget is None:
        budget = population_size * (1 + generations)
    if budget < population_size:
        raise ValueError("evaluation budget must cover the initial population")
    milestones = sorted(set(milestones))
    if any(fe < 1 or fe > budget for fe in milestones):
        raise ValueError("milestones must lie within the evaluation budget")

    def evaluate(points):
        result = objective(points) if batched else [objective(point) for point in points]
        result = np.asarray(result, dtype=float)
        if result.shape != (len(points),) or not np.all(np.isfinite(result)):
            raise ValueError("objective must return one finite value per evaluated candidate")
        return result

    rng = np.random.default_rng(seed)
    history = deque(maxlen=MADE.reward_window)
    historical_crossover = MADE.crossover_initial
    parabolic = variant in {"MADE", "PF", "NoJoint"}
    historical = variant in {"MADE", "HI", "NoJoint"}
    multi_strategy = variant in {"MADE", "MS", "NoJoint"}
    shade = _ShadeMemory(len(bounds), variant) if variant in {"SHADE", "L-SHADE"} else None
    population = rng.uniform(lower, upper, size=(population_size, len(bounds)))
    fitness = evaluate(population)
    evaluations = len(population)
    checkpoints = {fe: float(fitness[:fe].min()) for fe in milestones if fe <= evaluations}
    generation = 0
    while evaluations < budget:
        size = len(population)
        trial_count = min(size, budget - evaluations)
        targets = np.arange(trial_count)
        parents = population[targets].copy()
        previous_best = float(fitness.min())
        if shade is not None:
            mutant, scaling, crossover = shade.sample(rng, targets, population, fitness)
        else:
            first, second, third = _donors(rng, targets, size)
            if parabolic:
                # Number completed prior to the current generation, starting at g = 0.
                rho = (1 - min(generation, generations) / max(1, generations)) ** 2
                beta = np.where(fitness[targets] <= np.median(fitness), rng.random(trial_count), 1.0)
                scaling = MADE.scale_min + rho * (MADE.scale_max - MADE.scale_min) * beta
            else:
                scaling = np.full(trial_count, DE.scale)
            mutant = population[first] + scaling[:, None] * (population[second] - population[third])
            strategy = np.zeros(trial_count, dtype=int)
            if multi_strategy:
                p_random = (
                    strategy_probability(population, upper - lower, history) if variant == "MADE" else 0.5
                )
                strategy = (rng.random(trial_count) >= p_random).astype(int)
                use_best = strategy == 1
                mutant[use_best] = population[fitness.argmin()] + scaling[use_best, None] * (
                    population[first[use_best]] - population[second[use_best]]
                )
            crossover = (
                np.clip(rng.normal(historical_crossover, MADE.crossover_noise_sd, trial_count), 0.0, 1.0)
                if historical
                else np.full(trial_count, DE.crossover)
            )
        mask = rng.random(parents.shape) < crossover[:, None]
        mask[np.arange(trial_count), rng.integers(len(bounds), size=trial_count)] = True
        trials = np.where(mask, mutant, parents)
        if repair == "clip":
            trials = np.clip(trials, lower, upper)
        else:
            trials = _midpoint_repair(trials, parents, lower, upper)
        results = evaluate(trials)
        gains = np.maximum(0.0, fitness[targets] - results)
        accepted = targets[results <= fitness[targets]]
        population[accepted] = trials[accepted]
        fitness[accepted] = results[accepted]
        for fe in milestones:
            if evaluations < fe <= evaluations + trial_count:
                checkpoints[fe] = min(previous_best, float(results[: fe - evaluations].min()))
        evaluations += trial_count
        if historical:
            successes = crossover[gains > 0]
            if successes.sum() > 0:
                learning_rate = MADE.crossover_learning_rate
                historical_crossover = (1.0 - learning_rate) * historical_crossover + learning_rate * (
                    (successes @ successes) / successes.sum()
                )
        if variant == "MADE":
            history.append(np.stack((np.bincount(strategy, weights=gains, minlength=2),
                                     np.bincount(strategy, minlength=2))))
        if shade is not None:
            new_size = size
            if shade.linear_reduction:
                new_size = round(population_size + (LSHADE.min_population_size - population_size) * evaluations / budget)
                survivors = np.argsort(fitness, kind="stable")[:new_size]
                population, fitness = population[survivors], fitness[survivors]
            shade.update(rng, parents, scaling, crossover, gains, new_size)
        generation += 1
    best = int(fitness.argmin())
    return OptimizationResult(population[best].copy(), float(fitness[best]), evaluations, checkpoints)
