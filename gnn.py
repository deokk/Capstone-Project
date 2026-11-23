"""A power-control model that does not care how many routers there are.

Every model so far takes a flattened K x K channel matrix and emits K x 5
logits, so its first and last layers are sized by K and it can only ever run at
the K it was trained on. A deployment would have to retrain whenever a router is
added.

This model works on the interference graph instead. Router k and the device it
serves are one node, carrying its own link gain H[k, k]. The directed edge from
m to k carries the interference gain H[k, m], and the reverse edge carries
H[m, k]. Messages are pooled with operations that ignore ordering and count, so
the same weights apply to any number of routers: the layer sizes depend on the
feature width, never on K.

Two choices follow from what the earlier experiments found.

The output stays one score per (router, candidate) pair, the same shape the
DNNs produce. That is deliberate: section 9.11 showed the loss attributed to
factorized models came from decoding them with independent argmax, and the
top-N decoder in `decoding.py` already reads its router count from the array
shape, so it works here unchanged.

Normalisation uses one global mean and standard deviation rather than per-entry
statistics. The fixed-K scripts standardise each of the 36 matrix entries
separately, which cannot transfer to a different K. Gains are log-scaled first
because they span many orders of magnitude.
"""

import numpy as np
import torch
from torch import nn

HIDDEN_SIZE = 64
MESSAGE_ROUNDS = 3
LOG_EPSILON = 1e-30


def normalize_channel(H, mean, std):
    """Log-scale gains, then standardise with scalars that do not depend on K."""
    return (torch.log10(H + LOG_EPSILON) - mean) / std


def channel_statistics(H):
    """One mean and one standard deviation over every gain in the dataset."""
    scaled = np.log10(np.asarray(H, dtype=np.float64) + LOG_EPSILON)
    return float(scaled.mean()), float(max(scaled.std(), 1e-12))


class MessageRound(nn.Module):
    """One round of passing interference information between routers.

    Each ordered pair (k, m) forms a message from the state of both nodes and
    the two gains between them. Node k pools the messages it receives. Pooling
    is max and mean together: max keeps the single worst interferer visible,
    which is what usually decides whether a link should be on at all, while mean
    tracks the aggregate load. Both ignore ordering, so the model stays
    permutation equivariant, and neither depends on how many neighbours there
    are.
    """

    def __init__(self, hidden_size):
        super().__init__()
        self.message = nn.Sequential(
            nn.Linear(2 * hidden_size + 2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.update = nn.Sequential(
            nn.Linear(3 * hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, state, interference, mask):
        """state [B, K, H], interference [B, K, K, 2], mask [B, K, K, 1]."""
        routers = state.shape[1]
        receiver = state.unsqueeze(2).expand(-1, -1, routers, -1)
        sender = state.unsqueeze(1).expand(-1, routers, -1, -1)

        messages = self.message(torch.cat([receiver, sender, interference], dim=-1))
        messages = messages * mask

        # A router never interferes with itself, so the diagonal is masked out
        # and the mean divides by the neighbour count rather than by K.
        neighbours = mask.sum(dim=2).clamp(min=1.0)
        pooled_mean = messages.sum(dim=2) / neighbours
        pooled_max = messages.masked_fill(mask == 0, float("-inf")).max(dim=2).values
        pooled_max = torch.nan_to_num(pooled_max, neginf=0.0)

        return self.update(torch.cat([state, pooled_mean, pooled_max], dim=-1))


class PowerControlGNN(nn.Module):
    """Score every power candidate for every router, for any router count."""

    def __init__(self, num_candidates, hidden_size=HIDDEN_SIZE, rounds=MESSAGE_ROUNDS):
        super().__init__()
        self.num_candidates = num_candidates
        # The node feature is the router's own link gain; a router has no other
        # private information in this model.
        self.encode = nn.Sequential(
            nn.Linear(1, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.rounds = nn.ModuleList(MessageRound(hidden_size) for _ in range(rounds))
        self.readout = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_candidates),
        )

    def forward(self, H_normalized):
        """H_normalized [B, K, K] -> logits [B, K, num_candidates]."""
        batch, routers, _ = H_normalized.shape
        device = H_normalized.device

        own_gain = torch.diagonal(H_normalized, dim1=1, dim2=2).unsqueeze(-1)
        state = self.encode(own_gain)

        # Edge features are both directions of the pair: what m does to k, and
        # what k does to m. Interference is not symmetric, so both matter.
        interference = torch.stack([H_normalized, H_normalized.transpose(1, 2)], dim=-1)
        eye = torch.eye(routers, device=device).view(1, routers, routers, 1)
        mask = (1.0 - eye).expand(batch, -1, -1, -1)

        for message_round in self.rounds:
            state = state + message_round(state, interference, mask)

        return self.readout(state)


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters())
