"""Local search over discrete power vectors, as a reference where full search cannot run.

Past sections measured every method against the exhaustive optimum. That stops
being possible well before the router counts this project now wants to reach:
exhaustive search costs len(POWER_CANDIDATES) ** K per sample, which is about a
second at K = 10, fifty minutes at K = 15 and a hundred days at K = 20.

This is the stand-in. Starting from a power vector it repeatedly applies the
best single-router change, then the best change to any pair of routers, until
nothing improves. Pair moves matter: switching one router on is often a loss
unless another switches off at the same time, and single-router hill climbing
cannot see that. Measured against the known optimum, single moves alone reach
99.84% at K = 6, while adding pair moves reaches 99.98% there and finds the
exact optimum on every sample tested at K = 10.

It is still a heuristic and never proves optimality, so results based on it are
reported as a ratio to the best solution found, not to the optimum.
"""

import itertools

import numpy as np

from communication import compute_capacity_for_powers
from experiment_config import NOISE_POWER, POWER_CANDIDATES

DEFAULT_RESTARTS = 5
MAX_SWEEPS = 60


def capacity_of(H, power):
    return float(compute_capacity_for_powers(H, power[np.newaxis, :], NOISE_POWER)[0])


def refine(H, power, candidates=POWER_CANDIDATES, max_sweeps=MAX_SWEEPS):
    """Improve one power vector until no single or pair change helps."""
    power = np.asarray(power, dtype=np.float64).copy()
    routers = len(power)
    best = capacity_of(H, power)

    pairs = list(itertools.combinations(range(routers), 2))
    pair_grid = np.array(list(itertools.product(candidates, candidates)))

    for _ in range(max_sweeps):
        improved = False

        for router in range(routers):
            trials = np.tile(power, (len(candidates), 1))
            trials[:, router] = candidates
            capacities = compute_capacity_for_powers(H, trials, NOISE_POWER)
            winner = int(capacities.argmax())
            if capacities[winner] > best + 1e-12:
                best, power, improved = float(capacities[winner]), trials[winner].copy(), True

        for first, second in pairs:
            trials = np.tile(power, (len(pair_grid), 1))
            trials[:, first] = pair_grid[:, 0]
            trials[:, second] = pair_grid[:, 1]
            capacities = compute_capacity_for_powers(H, trials, NOISE_POWER)
            winner = int(capacities.argmax())
            if capacities[winner] > best + 1e-12:
                best, power, improved = float(capacities[winner]), trials[winner].copy(), True

        if not improved:
            break

    return best, power


def best_effort(H, routers, rng, restarts=DEFAULT_RESTARTS, seeds=()):
    """Best vector found from all-off, the given seeds, and random restarts.

    Passing a model's own output in `seeds` makes the result an upper bound on
    what that model left on the table: the search can only improve on it.
    """
    best, best_power = refine(H, np.zeros(routers))

    for seed_power in seeds:
        capacity, power = refine(H, seed_power)
        if capacity > best:
            best, best_power = capacity, power

    for _ in range(max(restarts - 1, 0)):
        capacity, power = refine(H, rng.choice(POWER_CANDIDATES, size=routers))
        if capacity > best:
            best, best_power = capacity, power

    return best, best_power
