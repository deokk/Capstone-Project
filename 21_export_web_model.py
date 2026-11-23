"""Export the trained model so a browser can run it without PyTorch.

The December simulator has to answer while someone drags a node around, which
rules out a round trip to a server. It also has to work in a lecture hall with
no network, which argues against pulling a runtime from a CDN.

The model makes that easy. It is 95,941 parameters and sixteen small matrix
multiplies, so a few hundred lines of plain JavaScript run it faster than a
WebAssembly runtime would load. This script writes the weights, the two
normalisation scalars and everything else `web/power-control.js` needs.

It also writes test vectors: channel matrices at several router counts together
with the logits PyTorch produced for them. The JavaScript port is only
trustworthy if it reproduces those numbers, and `web/verify.html` checks exactly
that.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiment_config import (
    AREA_SIZE,
    MIN_DISTANCE,
    NOISE_POWER,
    PATHLOSS_EXPONENT,
    POWER_CANDIDATES,
    RANDOM_SEED,
    RESULTS_DIR,
)
from communication import compute_capacity_for_powers
from decoding import DEFAULT_TOP_N, decode_scores
from fullsearch import FullSearch
from localsearch import best_effort
from gnn import HIDDEN_SIZE, LOG_EPSILON, MESSAGE_ROUNDS, PowerControlGNN, normalize_channel

DEFAULT_OUTPUT = Path("web") / "model.json"
# Matches FULL_SEARCH_LIMIT in web/baselines.js.
FULL_SEARCH_LIMIT = 500_000
TEST_K_VALUES = (4, 6, 10, 15)
TEST_SAMPLES = 3


class WeightStore:
    """Collects every layer's parameters into one Float32 buffer.

    The JSON only records where each layer's weights start; the numbers
    themselves go to a sibling `.bin` file. As text, 95,941 float32 values took
    about 2 MB (twenty characters each); as raw float32 they take 375 KB, and
    the browser maps them straight into typed arrays without parsing.
    """

    def __init__(self):
        self.chunks = []
        self.count = 0

    def add(self, array):
        values = np.ascontiguousarray(array.detach().numpy().reshape(-1), dtype="<f4")
        offset = self.count
        self.chunks.append(values)
        self.count += values.size
        return offset

    def to_bytes(self):
        return np.concatenate(self.chunks).tobytes()


def layer_to_json(linear, store):
    """One dense layer: its shape plus offsets into the weight buffer.

    PyTorch stores weights as [out, in]; they are written row-major in that same
    order, and the JavaScript side indexes them the same way.
    """
    return {
        "in": linear.in_features,
        "out": linear.out_features,
        "weight_offset": store.add(linear.weight),
        "bias_offset": store.add(linear.bias),
    }


def sequential_to_json(block, store):
    """Dense layers of an nn.Sequential, in order, skipping activations."""
    return [layer_to_json(layer, store) for layer in block if isinstance(layer, torch.nn.Linear)]


def make_test_vectors(model, mean, std, seed):
    """Channels, logits, and the decisions PyTorch reaches from them.

    Matching logits is necessary but not what matters. The port is used to pick
    a power vector, so the recorded decisions are the real check: a small
    numerical drift that never changes the chosen vector is harmless, and one
    that does is a defect however small it looks.
    """
    rng = np.random.default_rng(seed)
    cases = []

    for routers in TEST_K_VALUES:
        router_xy = rng.uniform(0.0, AREA_SIZE, size=(TEST_SAMPLES, routers, 2))
        device_xy = rng.uniform(0.0, AREA_SIZE, size=(TEST_SAMPLES, routers, 2))
        displacement = device_xy[:, :, np.newaxis, :] - router_xy[:, np.newaxis, :, :]
        distance = np.maximum(np.linalg.norm(displacement, axis=-1), MIN_DISTANCE)
        H = 1.0 / distance ** PATHLOSS_EXPONENT

        with torch.no_grad():
            logits = model(
                normalize_channel(torch.tensor(H, dtype=torch.float32), mean, std)
            ).numpy()

        H_flat = H.reshape(TEST_SAMPLES, -1)
        # Exhaustive search only where the browser could also run it, so the
        # JavaScript port has something exact to be checked against.
        search = (
            FullSearch(routers, POWER_CANDIDATES, NOISE_POWER)
            if len(POWER_CANDIDATES) ** routers <= FULL_SEARCH_LIMIT
            else None
        )
        local_rng = np.random.default_rng(seed + routers)
        decisions = {
            budget: decode_scores(logits, H_flat, joint_head=False, top_n=budget)
            for budget in (1, DEFAULT_TOP_N)
        }

        for index in range(TEST_SAMPLES):
            cases.append(
                {
                    "k": routers,
                    "H": H[index].reshape(-1).tolist(),
                    "logits": logits[index].reshape(-1).tolist(),
                    "argmax_power": decisions[1][index].tolist(),
                    "topn_power": decisions[DEFAULT_TOP_N][index].tolist(),
                    "topn_capacity": float(
                        compute_capacity_for_powers(
                            H[index], decisions[DEFAULT_TOP_N][index][np.newaxis, :], NOISE_POWER
                        )[0]
                    ),
                }
            )
            if search is not None:
                capacity, power = search.best(H[index])
                cases[-1]["optimum_capacity"] = float(capacity)
                cases[-1]["optimum_power"] = power.tolist()
            # Local search is a heuristic with random restarts, so only its
            # deterministic all-off start is comparable across languages.
            cases[-1]["local_from_off_capacity"] = float(
                best_effort(H[index], routers, local_rng, restarts=1)[0]
            )
    return cases


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=RESULTS_DIR / "gnn_model.pt")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


def main():
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

    model = PowerControlGNN(num_candidates=len(POWER_CANDIDATES))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    mean = float(checkpoint["input_mean"])
    std = float(checkpoint["input_std"])

    store = WeightStore()
    weights_path = args.output.with_suffix(".weights.bin")
    payload = {
        "format": 2,
        "weights_file": weights_path.name,
        "trained_on_k": checkpoint.get("train_k"),
        "hidden_size": HIDDEN_SIZE,
        "rounds": MESSAGE_ROUNDS,
        "num_candidates": len(POWER_CANDIDATES),
        "default_top_n": DEFAULT_TOP_N,
        "power_candidates": POWER_CANDIDATES.tolist(),
        "noise_power": NOISE_POWER,
        "log_epsilon": LOG_EPSILON,
        "input_mean": mean,
        "input_std": std,
        "channel": {
            "area_size": AREA_SIZE,
            "pathloss_exponent": PATHLOSS_EXPONENT,
            "min_distance": MIN_DISTANCE,
        },
        "encode": sequential_to_json(model.encode, store),
        "message_rounds": [
            {
                "message": sequential_to_json(round_module.message, store),
                "update": sequential_to_json(round_module.update, store),
            }
            for round_module in model.rounds
        ],
        "readout": sequential_to_json(model.readout, store),
        "test_vectors": make_test_vectors(model, mean, std, args.seed),
    }
    payload["weights_count"] = store.count

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload), encoding="utf-8")
    weights_path.write_bytes(store.to_bytes())

    json_kb = args.output.stat().st_size / 1024
    bin_kb = weights_path.stat().st_size / 1024
    print(f"Saved {args.output} ({json_kb:.0f} KB) and {weights_path} ({bin_kb:.0f} KB, "
          f"{store.count:,} float32 parameters)")
    print(f"  trained on K = {payload['trained_on_k']}")
    print(f"  test vectors: {len(payload['test_vectors'])} cases at K = {list(TEST_K_VALUES)}")


if __name__ == "__main__":
    main()
