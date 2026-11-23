"""Train a branching DQN that gives every router its own Q-head.

05_train_dqn.py treats one complete power vector as a single action, so its
output layer needs len(POWER_CANDIDATES) ** K neurons: 15,625 at K = 6, and
1.95 billion at K = 10. With that many actions, 50,000 episodes visit each one
about three times, which is why that agent learns slowly and varies across seeds.

Here each router gets its own head instead, so the output is K x
len(POWER_CANDIDATES) -- 30 values at K = 6 -- the same shape the two DNNs
already produce. Every hyperparameter below matches 05_train_dqn.py so the
comparison isolates the architecture.

Two credit-assignment schemes are available through --reward:

global      Every head regresses the same network sum capacity. Each head then
            learns the value of its own candidate averaged over whatever the
            other routers happened to pick. Turning a router ON always raises
            its own rate while the interference it causes lands on the other
            heads, so every router reads ON as profitable and the agent keeps
            far too many links alive.

difference  Head k regresses C(a) - C(a with router k forced OFF), the exact
            marginal contribution of that router to the global objective. The
            interference a router inflicts on the others is now subtracted from
            its own reward. An already-OFF router scores 0, so a head selects
            OFF whenever every positive power would hurt the network.
"""

import argparse
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn

from artifact_metadata import config_signature, require_compatible_metadata, write_metadata
from communication import compute_sample_capacities, compute_sum_capacity
from experiment_config import (
    DATA_DIR,
    EPSILON,
    INPUT_DIM,
    K,
    NOISE_POWER,
    NUM_POWER_CANDIDATES,
    OUTPUT_DIM,
    POWER_CANDIDATES,
    RANDOM_SEED,
    RESULTS_DIR,
)
from training_utils import (
    DEVICE_CHOICES,
    move_batch,
    print_runtime,
    resolve_device,
    runtime_details,
    seed_everything,
)

# Identical to 05_train_dqn.py.
EPISODES = 50000
BATCH_SIZE = 128
BUFFER_CAPACITY = 50000
WARMUP_STEPS = 1000
LEARNING_RATE = 1e-3
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY_STEPS = 40000
GAMMA = 0.0
PRINT_EVERY = 1000

ON_THRESHOLD = 1e-5
REWARD_MODES = ("global", "difference")
ARTIFACT_NAMES = {
    "global": ("branching_dqn", "branching_dqn"),
    "difference": ("branching_dqn_diff", "branching_dqn_difference"),
}


class ReplayBuffer:
    """Replay buffer for one-step transitions: state, action vector, reward."""

    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def __len__(self):
        return len(self.buffer)

    def push(self, state, actions, head_rewards):
        self.buffer.append((state, actions, head_rewards))

    def sample(self, batch_size):
        indices = np.random.choice(len(self.buffer), size=batch_size, replace=False)
        states, actions, head_rewards = zip(*(self.buffer[i] for i in indices))
        return (
            torch.tensor(np.array(states), dtype=torch.float32),
            torch.tensor(np.array(actions), dtype=torch.long),
            torch.tensor(np.array(head_rewards), dtype=torch.float32),
        )


class BranchingDQN(nn.Module):
    """Map a channel state to one Q-value per (router, power candidate) pair."""

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 200),
            nn.ReLU(),
            nn.Linear(200, 200),
            nn.ReLU(),
            nn.Linear(200, output_dim),
        )

    def forward(self, x):
        q_values = self.net(x)
        if q_values.shape[1] != OUTPUT_DIM:
            raise ValueError(f"Branching DQN output must have {OUTPUT_DIM} columns.")

        q_values = q_values.view(-1, K, NUM_POWER_CANDIDATES)
        if q_values.shape[1:] != (K, NUM_POWER_CANDIDATES):
            raise ValueError(f"Q-values must reshape to [batch, {K}, {NUM_POWER_CANDIDATES}].")

        return q_values


def load_data():
    H_train = np.loadtxt(DATA_DIR / "H_train.dat")
    H_test = np.loadtxt(DATA_DIR / "H_test.dat")
    label_test = np.loadtxt(DATA_DIR / "label_test.dat")

    if H_train.shape[1] != INPUT_DIM or H_test.shape[1] != INPUT_DIM:
        raise ValueError(f"H_train and H_test must have {INPUT_DIM} columns.")
    if label_test.shape[1] != K + 1:
        raise ValueError(f"label_test must have {K + 1} columns.")

    if label_test.shape[0] < H_test.shape[0]:
        print(
            f"Warning: label_test has {label_test.shape[0]} rows, "
            f"but H_test has {H_test.shape[0]} rows. "
            f"Using the first {label_test.shape[0]} H_test rows."
        )
        H_test = H_test[: label_test.shape[0]]

    if label_test.shape[0] != H_test.shape[0]:
        raise ValueError("H_test rows and label_test rows do not match.")

    return H_train, H_test, label_test


def normalize_H(H_train, H_test):
    """Log-scale small channel gains, then standardize using train statistics."""
    X_train = np.log10(H_train + EPSILON)
    X_test = np.log10(H_test + EPSILON)

    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True)
    std = np.maximum(std, 1e-12)

    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    return X_train.astype(np.float32), X_test.astype(np.float32), mean, std


def indices_to_powers(indices):
    powers = POWER_CANDIDATES[indices]
    if not np.all(np.isin(powers, POWER_CANDIDATES)):
        raise ValueError("Selected powers must be valid power candidates.")
    return powers


def compute_rewards(H_row, action_indices, reward_mode):
    """Return the network sum capacity and the reward each head regresses."""
    powers = indices_to_powers(action_indices)

    if reward_mode == "global":
        capacity = compute_sum_capacity(H_row.reshape(K, K), powers, NOISE_POWER)
        return capacity, np.full(K, capacity)

    # Row 0 is the chosen power vector; row k+1 is that vector with router k off.
    variants = np.tile(powers, (K + 1, 1))
    variants[1:][np.arange(K), np.arange(K)] = 0.0
    capacities = compute_sample_capacities(np.tile(H_row, (K + 1, 1)), variants, K, NOISE_POWER)
    return capacities[0], capacities[0] - capacities[1:]


def epsilon_by_episode(episode):
    fraction = min(episode / EPSILON_DECAY_STEPS, 1.0)
    return EPSILON_START + fraction * (EPSILON_END - EPSILON_START)


def choose_actions(model, state, epsilon, device):
    """Epsilon-greedy per router, so every (router, candidate) pair gets explored."""
    model.eval()
    with torch.no_grad():
        state_tensor = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        greedy = model(state_tensor).argmax(dim=2)[0].cpu().numpy()

    explore = np.random.random(K) < epsilon
    random_actions = np.random.randint(NUM_POWER_CANDIDATES, size=K)
    return np.where(explore, random_actions, greedy).astype(np.int64)


def update_dqn(model, optimizer, replay_buffer, device, batch_size):
    states, actions, head_rewards = replay_buffer.sample(batch_size)
    states = move_batch(states, device)
    actions = move_batch(actions, device)
    head_rewards = move_batch(head_rewards, device)

    q_values = model(states)
    q_pred = q_values.gather(2, actions.unsqueeze(2)).squeeze(2)

    # One-step contextual bandit: GAMMA = 0, so the target is the reward itself.
    loss = nn.functional.mse_loss(q_pred, head_rewards)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.item()


def train_branching_dqn(X_train, H_train, device, episodes, batch_size, reward_mode):
    model = BranchingDQN(INPUT_DIM, OUTPUT_DIM).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    replay_buffer = ReplayBuffer(BUFFER_CAPACITY)

    recent_rewards = deque(maxlen=PRINT_EVERY)
    recent_losses = deque(maxlen=PRINT_EVERY)

    warmup_steps = max(WARMUP_STEPS, batch_size)
    for episode in range(1, episodes + 1):
        sample_index = np.random.randint(H_train.shape[0])
        state = X_train[sample_index]

        epsilon = epsilon_by_episode(episode)
        actions = choose_actions(model, state, epsilon, device)
        capacity, head_rewards = compute_rewards(H_train[sample_index], actions, reward_mode)

        replay_buffer.push(state, actions, head_rewards)
        recent_rewards.append(capacity)

        if len(replay_buffer) >= warmup_steps:
            model.train()
            recent_losses.append(update_dqn(model, optimizer, replay_buffer, device, batch_size))

        if episode == 1 or episode % PRINT_EVERY == 0:
            average_loss = np.mean(recent_losses) if recent_losses else 0.0
            print(
                f"Episode {episode:5d}/{episodes}, "
                f"epsilon: {epsilon:.3f}, "
                f"average sum capacity: {np.mean(recent_rewards):.6e}, "
                f"DQN loss: {average_loss:.6e}"
            )

    return model


def evaluate_model(model, X_test, H_test, label_test, device):
    model.eval()
    with torch.no_grad():
        X_tensor = move_batch(torch.from_numpy(X_test), device)
        action_indices = model(X_tensor).argmax(dim=2).cpu().numpy()

    predicted_power = indices_to_powers(action_indices)
    fullsearch_capacity = label_test[:, 0]

    capacity = np.zeros(H_test.shape[0])
    for i in range(H_test.shape[0]):
        capacity[i] = compute_sum_capacity(H_test[i].reshape(K, K), predicted_power[i], NOISE_POWER)

    capacity_ratio = capacity / fullsearch_capacity
    active_routers = (predicted_power >= ON_THRESHOLD).sum(axis=1)

    result = np.column_stack(
        [
            np.arange(1, H_test.shape[0] + 1),
            fullsearch_capacity,
            capacity,
            capacity_ratio,
            predicted_power,
        ]
    )

    print(f"Average full-search capacity: {np.mean(fullsearch_capacity):.6e}")
    print(f"Average branching DQN capacity: {np.mean(capacity):.6e}")
    print(f"Average capacity ratio: {np.mean(capacity_ratio):.6e}")
    print(f"Average active routers: {np.mean(active_routers):.4f} / {K}")
    print(f"Samples with every router off: {int(np.sum(active_routers == 0))}")

    return result


def parse_args():
    parser = argparse.ArgumentParser(description="Train the branching power-control DQN.")
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--output-dir", type=str, default=str(RESULTS_DIR))
    parser.add_argument(
        "--reward",
        choices=REWARD_MODES,
        default="global",
        help="Reward each head regresses: the shared sum capacity, or this "
             "router's own marginal contribution to it.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.episodes <= 0 or args.batch_size <= 0:
        raise ValueError("episodes and batch-size must be positive.")

    require_compatible_metadata(DATA_DIR / "channel_metadata.json", "channel_data")
    require_compatible_metadata(DATA_DIR / "label_metadata.json", "fullsearch_labels")
    device = resolve_device(args.device)
    seed_everything(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print_runtime(device)
    print(f"Output neurons: {OUTPUT_DIM} (joint-action DQN would need {NUM_POWER_CANDIDATES ** K})")
    print(f"Reward per head: {args.reward}")

    prefix, stage = ARTIFACT_NAMES[args.reward]
    H_train, H_test, label_test = load_data()
    X_train, X_test, mean, std = normalize_H(H_train, H_test)

    model = train_branching_dqn(
        X_train, H_train, device, args.episodes, args.batch_size, args.reward
    )
    result = evaluate_model(model, X_test, H_test, label_test, device)
    runtime = runtime_details(device)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "K": K,
            "power_candidates": POWER_CANDIDATES,
            "input_mean": mean,
            "input_std": std,
            "epsilon": EPSILON,
            "gamma": GAMMA,
            "noise_power": NOISE_POWER,
            "config_signature": config_signature(),
            "training_seed": args.seed,
            "reward_mode": args.reward,
            "runtime": runtime,
        },
        output_dir / f"{prefix}_model.pt",
    )

    np.savetxt(output_dir / f"{prefix}_result.dat", result)
    write_metadata(
        output_dir / f"{prefix}_metadata.json",
        stage,
        {
            "episodes": args.episodes,
            "batch_size": args.batch_size,
            "learning_rate": LEARNING_RATE,
            "gamma": GAMMA,
            "training_seed": args.seed,
            "reward_mode": args.reward,
            "output_dim": OUTPUT_DIM,
            "joint_action_dim": NUM_POWER_CANDIDATES ** K,
            "runtime": runtime,
        },
    )
    print(f"Saved {output_dir / f'{prefix}_model.pt'}")
    print(f"Saved {output_dir / f'{prefix}_result.dat'}")


if __name__ == "__main__":
    main()
