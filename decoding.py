"""Turn model scores into one transmit-power vector per sample.

Every learned method except the joint DQN produces one score per
(router, power candidate) pair. The obvious way to read those scores is to let
each router take its own best candidate, but that cannot express a joint choice
such as "turn exactly one of router 1 and router 2 on". In an interference
channel that matters: switching a router on raises its own rate and lowers
everyone else's, so the routers have to be chosen together.

Top-N decoding fixes the selection step without touching the trained scores.
It ranks complete power vectors by their summed score, computes the real sum
capacity of the best N, and keeps the winner. Only the channel matrix H is
needed, never the full-search label, so the same procedure runs at deployment.

A complete vector's score is the sum of K independent per-router scores, so the
best N vectors can be found with a heap instead of listing all
len(POWER_CANDIDATES) ** K of them. That keeps decoding usable as K grows, which
is the whole point of choosing a factorized model. `topn_indices_bruteforce`
keeps the naive version as a reference for tests.
"""

import heapq
import itertools

import numpy as np
import torch
from torch import nn

from communication import compute_sample_capacities
from fairness import SUM, sample_objective_values
from experiment_config import (
    K,
    NOISE_POWER,
    NUM_ACTIONS,
    NUM_POWER_CANDIDATES,
    POWER_CANDIDATES,
)

HIDDEN_SIZE = 200
FACTORED_OUTPUT_DIM = K * NUM_POWER_CANDIDATES
DEFAULT_TOP_N = 10
CHUNK_SIZE = 200


def build_scoring_network(output_dim):
    """Recreate the K*K -> 200 -> 200 -> output_dim architecture shared by 03/04/05/05b."""
    return nn.Sequential(
        nn.Linear(K * K, HIDDEN_SIZE),
        nn.ReLU(),
        nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
        nn.ReLU(),
        nn.Linear(HIDDEN_SIZE, output_dim),
    )


def joint_power_table():
    """Power vectors in the joint DQN's own action order.

    05_train_dqn.py varies router 0 fastest, which is the reverse of
    itertools.product. Using the wrong order silently pairs every action with
    the wrong power vector.
    """
    table = np.zeros((NUM_ACTIONS, K))
    for action_index in range(NUM_ACTIONS):
        value = action_index
        for router_index in range(K):
            table[action_index, router_index] = POWER_CANDIDATES[value % NUM_POWER_CANDIDATES]
            value //= NUM_POWER_CANDIDATES
    return table


def load_scores(checkpoint_path, H_flat, joint_head):
    """Score every sample with a trained checkpoint. Nothing is retrained."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    network = build_scoring_network(NUM_ACTIONS if joint_head else FACTORED_OUTPUT_DIM)
    network.load_state_dict(
        {key.replace("net.", ""): value for key, value in checkpoint["model_state_dict"].items()}
    )
    network.eval()

    normalized = (
        np.log10(H_flat + checkpoint["epsilon"]) - checkpoint["input_mean"]
    ) / checkpoint["input_std"]
    with torch.no_grad():
        scores = network(torch.tensor(normalized, dtype=torch.float32)).numpy()

    if not joint_head:
        scores = scores.reshape(-1, K, NUM_POWER_CANDIDATES)
    return scores


def topn_indices(router_scores, top_n):
    """Best `top_n` candidate-index vectors for one sample, best first.

    `router_scores` is [routers, candidates]; both sizes come from the array so
    this also works for the variable-K models planned later. A complete vector
    scores the sum of the candidate it picks for each router, so the best
    vectors can be reached by starting from every router's favourite and
    repeatedly demoting one router by a single rank. A max-heap over those moves
    yields them in order after visiting O(top_n * routers) states instead of all
    candidates ** routers of them.
    """
    routers, candidates = router_scores.shape
    order = np.argsort(-router_scores, axis=1)
    ranked = np.take_along_axis(router_scores, order, axis=1)

    start = (0,) * routers
    # Negate because heapq is a min-heap and we want the highest score first.
    heap = [(-ranked[:, 0].sum(), start)]
    seen = {start}
    chosen = []

    while heap and len(chosen) < top_n:
        negative_score, ranks = heapq.heappop(heap)
        chosen.append([order[router, rank] for router, rank in enumerate(ranks)])

        for router in range(routers):
            if ranks[router] + 1 >= candidates:
                continue
            successor = list(ranks)
            successor[router] += 1
            successor = tuple(successor)
            if successor in seen:
                continue
            seen.add(successor)
            demotion = ranked[router, ranks[router]] - ranked[router, successor[router]]
            heapq.heappush(heap, (negative_score + demotion, successor))

    return np.array(chosen, dtype=np.int64)


def topn_indices_bruteforce(router_scores, top_n):
    """Reference implementation that lists every vector. Only for tests."""
    routers, candidates = router_scores.shape
    combinations = np.array(list(itertools.product(range(candidates), repeat=routers)))
    totals = router_scores[np.arange(routers), combinations].sum(axis=1)
    return combinations[np.argsort(-totals)[:top_n]]


def candidate_vectors(scores, joint_head, max_n):
    """Best `max_n` complete power vectors per sample, best-scoring first.

    Returns [samples, max_n, K]. The joint DQN scores whole vectors, so its
    candidates come straight from its action table; a factorized model needs the
    heap above to combine its per-router scores.
    """
    if not joint_head:
        return np.stack([POWER_CANDIDATES[topn_indices(sample, max_n)] for sample in scores])

    # argpartition finds the max_n best actions without sorting all 5**K of them.
    rows = np.arange(len(scores))[:, None]
    partitioned = np.argpartition(-scores, max_n, axis=1)[:, :max_n]
    order = partitioned[rows, np.argsort(-scores[rows, partitioned], axis=1)]
    return joint_power_table()[order]


def candidate_scores(candidates, H_flat, objective=SUM):
    """Objective value of every candidate. Returns [samples, max_n].

    Re-scoring is what turns per-router scores into a joint decision, so it has
    to use the objective the model was trained for. Decoding a fairness model by
    sum capacity would undo the training.
    """
    if objective == SUM:
        return candidate_capacities(candidates, H_flat)
    routers = candidates.shape[2]
    return np.stack(
        [
            sample_objective_values(objective, H_flat, candidates[:, rank], routers,
                                    NOISE_POWER)
            for rank in range(candidates.shape[1])
        ],
        axis=1,
    )


def candidate_capacities(candidates, H_flat):
    """Real sum capacity of every candidate. Returns [samples, max_n].

    The router count comes from the candidate shape rather than the configured
    K, so the same decoding serves the variable-K models.
    """
    routers = candidates.shape[2]
    return np.stack(
        [
            compute_sample_capacities(H_flat, candidates[:, rank], routers, NOISE_POWER)
            for rank in range(candidates.shape[1])
        ],
        axis=1,
    )


def decode_scores(scores, H_flat, joint_head, top_n, objective=SUM):
    """Pick the candidate with the highest real objective value, per sample.

    `top_n = 1` reduces to the decoding the training scripts already use: for a
    factorized model the score of a complete vector is separable, so its best
    vector is each router's own best candidate.
    """
    candidates = candidate_vectors(scores, joint_head, top_n)
    if top_n == 1:
        return candidates[:, 0]
    best = candidate_scores(candidates, H_flat, objective).argmax(axis=1)
    return candidates[np.arange(len(candidates)), best]


def capacity_by_budget(scores, H_flat, joint_head, top_n_values):
    """Sum capacity reached for each top-N budget, reusing one ranking.

    Returns {n: capacity array}. Ranking once and taking a running maximum keeps
    the whole curve as cheap as its largest budget.
    """
    max_n = max(top_n_values)
    capacities = candidate_capacities(candidate_vectors(scores, joint_head, max_n), H_flat)
    return {n: capacities[:, :n].max(axis=1) for n in top_n_values}


def decode_checkpoint(checkpoint_path, H, joint_head, top_n):
    """Load a checkpoint and return its chosen power vector for every sample.

    `H` is [samples, K, K]. Returns [samples, K].
    """
    H_flat = H.reshape(len(H), -1)
    scores = load_scores(checkpoint_path, H_flat, joint_head)
    return decode_scores(scores, H_flat, joint_head, top_n)
