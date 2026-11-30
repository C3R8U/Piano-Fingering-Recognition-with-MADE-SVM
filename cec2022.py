"""Vectorized CEC2022 Python reference evaluator at dimension 10.

Reference and input matrices: https://github.com/P-N-Suganthan/2022-SO-BO
The evaluator uses the function definitions in the official Python package.
"""
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from settings import CEC


OPTIMA = {
    1: 300.0, 2: 400.0, 3: 600.0, 4: 800.0, 5: 900.0, 6: 1800.0,
    7: 2000.0, 8: 2200.0, 9: 2300.0, 10: 2400.0, 11: 2600.0, 12: 2700.0,
}
DIMENSION = CEC.dimension


def _squares(z):
    return np.sum(z * z, axis=1)


def _zakharov(z):
    linear = z @ (0.5 * np.arange(1, z.shape[1] + 1))
    return _squares(z) + linear**2 + linear**4


def _rosenbrock(z):
    z = 0.02048 * z + 1.0
    return np.sum(100.0 * (z[:, :-1]**2 - z[:, 1:])**2 + (z[:, :-1] - 1.0)**2, axis=1)


def _schaffer7(z):
    radius = np.hypot(z[:, :-1], z[:, 1:])
    terms = np.sqrt(radius) * (1.0 + np.sin(50.0 * radius**0.2)**2)
    return terms.mean(axis=1)**2


def _rastrigin(z):
    z = 0.0512 * z
    return np.sum(z**2 - 10.0 * np.cos(2.0 * np.pi * z) + 10.0, axis=1)


def _levy(z):
    w = 1.0 + z / 4.0
    terms = (w[:, :-1] - 1.0)**2 * (1.0 + 10.0 * np.sin(np.pi * w[:, :-1] + 1.0)**2)
    return (
        np.sin(np.pi * w[:, 0])**2
        + np.sum(terms, axis=1)
        + (w[:, -1] - 1.0)**2 * (1.0 + np.sin(2.0 * np.pi * w[:, -1])**2)
    )


def _bent_cigar(z):
    return z[:, 0]**2 + 1.0e6 * _squares(z[:, 1:])


def _discus(z):
    return 1.0e6 * z[:, 0]**2 + _squares(z[:, 1:])


def _elliptic(z):
    return (z * z) @ (10.0**np.linspace(0.0, 6.0, z.shape[1]))


def _hgbat(z):
    z = 0.05 * z - 1.0
    r2, total = _squares(z), z.sum(axis=1)
    return np.sqrt(np.abs(r2**2 - total**2)) + (0.5 * r2 + total) / z.shape[1] + 0.5


def _katsuura(z):
    z = 0.05 * z
    powers = 2.0**np.arange(1, 33)
    scaled = z[:, :, None] * powers
    distance = np.abs(scaled - np.floor(scaled + 0.5)) @ (1.0 / powers)
    dimension = z.shape[1]
    terms = (1.0 + distance * np.arange(1, dimension + 1)) ** (10.0 / dimension**1.2)
    return 10.0 / dimension**2 * (np.prod(terms, axis=1) - 1.0)


def _ackley(z):
    return (
        np.e - 20.0 * np.exp(-0.2 * np.sqrt(np.mean(z * z, axis=1)))
        - np.exp(np.mean(np.cos(2.0 * np.pi * z), axis=1)) + 20.0
    )


def _schwefel(z):
    z = 10.0 * z + 4.209687462275036e2
    folded = np.sign(z) * (500.0 - np.mod(np.abs(z), 500.0))
    outside = np.abs(z) > 500.0
    applied = np.where(outside, folded, z)
    penalty = np.where(outside, ((np.abs(z) - 500.0) / 100.0)**2 / z.shape[1], 0.0)
    return np.sum(4.189828872724338e2 - applied * np.sin(np.sqrt(np.abs(applied))) + penalty, axis=1)


def _happycat(z):
    z = 0.05 * z - 1.0
    r2, total = _squares(z), z.sum(axis=1)
    return np.abs(r2 - z.shape[1])**0.25 + (0.5 * r2 + total) / z.shape[1] + 0.5


def _griewank_rosenbrock(z):
    z = 0.05 * z + 1.0
    term = 100.0 * (z**2 - np.roll(z, -1, axis=1))**2 + (z - 1.0)**2
    return np.sum(term**2 / 4000.0 - np.cos(term) + 1.0, axis=1)


def _expanded_schaffer6(z):
    radius2 = z**2 + np.roll(z, -1, axis=1)**2
    return np.sum(0.5 + (np.sin(np.sqrt(radius2))**2 - 0.5) / (1.0 + 0.001 * radius2)**2, axis=1)


def _griewank(z):
    z = 6.0 * z
    return 1.0 + _squares(z) / 4000.0 - np.prod(
        np.cos(z / np.sqrt(np.arange(1, z.shape[1] + 1))), axis=1
    )


# Each composition entry is (function, stretch multiplier, offset, spread, rotate).
COMPOSITION = {
    9: [
        (_rosenbrock, 1.0, 0, 10, True), (_elliptic, 1e-6, 200, 20, True),
        (_bent_cigar, 1e-26, 300, 30, True), (_discus, 1e-6, 100, 40, True),
        (_elliptic, 1e-6, 400, 50, False),
    ],
    10: [
        (_schwefel, 1.0, 0, 20, False), (_rastrigin, 1.0, 200, 10, True),
        (_hgbat, 1.0, 100, 10, True),
    ],
    11: [
        (_expanded_schaffer6, 5e-4, 0, 20, True), (_schwefel, 1.0, 200, 20, True),
        (_griewank, 10.0, 300, 30, True), (_rosenbrock, 1.0, 400, 30, True),
        (_rastrigin, 10.0, 200, 20, True),
    ],
    12: [
        (_hgbat, 10.0, 0, 10, True), (_rastrigin, 10.0, 300, 20, True),
        (_schwefel, 2.5, 500, 30, True), (_bent_cigar, 1e-26, 100, 40, True),
        (_elliptic, 1e-6, 400, 50, True), (_expanded_schaffer6, 5e-4, 200, 60, True),
    ],
}


class CEC2022:
    def __init__(self, function, parameter_directory):
        if function not in OPTIMA:
            raise ValueError("CEC2022 function must be in 1..12")
        self.function = function
        self.optimum = OPTIMA[function]
        source = Path(parameter_directory)
        if source.is_dir():
            self._load(function, lambda name, **options: np.loadtxt(source / name, **options))
        else:
            with ZipFile(source) as archive:
                def load_member(name, **options):
                    with archive.open(f"Python/input_data/{name}") as stream:
                        return np.loadtxt(stream, **options)

                self._load(function, load_member)

    def _load(self, function, load):
        self.rotation = load(f"M_{function}_D10.txt").reshape(-1, DIMENSION, DIMENSION)
        self.shift = load(f"shift_data_{function}.txt", ndmin=2)[:, :DIMENSION]
        self.shuffle = None
        if 6 <= function <= 8:
            self.shuffle = load(f"shuffle_data_{function}_D10.txt", dtype=int) - 1

    def __call__(self, values):
        x = np.asarray(values, dtype=float)
        if x.ndim != 2 or x.shape[1] != DIMENSION:
            raise ValueError("CEC2022 expects a matrix of candidates with 10 columns")
        function = self.function
        shifted = x - self.shift[0]
        if function == 3:
            # Reference F3 is Schaffer F7 evaluated on the pre-rotation buffer.
            error = _schaffer7(shifted)
        elif function >= 9:
            error = self._composition(x)
        else:
            rotated = shifted @ self.rotation[0].T
            if function <= 5:
                # The reference F4 rounding precedes a transform that reloads x.
                base = {1: _zakharov, 2: _rosenbrock, 4: _rastrigin, 5: _levy}[function]
                error = base(rotated)
            else:
                error = self._hybrid(rotated[:, self.shuffle])
        return self.optimum + error

    def _hybrid(self, z):
        if self.function == 6:
            return _bent_cigar(z[:, :4]) + _hgbat(z[:, 4:8]) + _rastrigin(z[:, 8:])
        if self.function == 7:
            # The reference Schaffer F7 reads the first coordinates of the
            # shuffled global buffer despite receiving the final slice.
            return (
                _hgbat(z[:, :1]) + _katsuura(z[:, 1:3]) + _ackley(z[:, 3:5])
                + _rastrigin(z[:, 5:7]) + _schwefel(z[:, 7:8]) + _schaffer7(z[:, :2])
            )
        return (
            _katsuura(z[:, :3]) + _happycat(z[:, 3:5]) + _griewank_rosenbrock(z[:, 5:7])
            + _schwefel(z[:, 7:8]) + _ackley(z[:, 8:])
        )

    def _composition(self, x):
        weighted = np.zeros(len(x))
        weight_total = np.zeros(len(x))
        entries = COMPOSITION[self.function]
        for i, (base, multiplier, offset, spread, rotate) in enumerate(entries):
            shifted = x - self.shift[i]
            distance_squared = _squares(shifted)
            denominator = np.sqrt(distance_squared)
            weight = np.divide(
                np.exp(-distance_squared / (2 * DIMENSION * spread**2)),
                denominator, out=np.full(len(x), 1e99), where=denominator != 0,
            )
            z = shifted @ self.rotation[i].T if rotate else shifted
            weighted += weight * (multiplier * base(z) + offset)
            weight_total += weight
        return weighted / weight_total
