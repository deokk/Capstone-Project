"""Single source of truth for the communication experiment."""

from pathlib import Path

import numpy as np


# Network and channel model
K = 6
AREA_SIZE = 100.0
PATHLOSS_EXPONENT = 3.0
MIN_DISTANCE = 1.0
TRAIN_SAMPLE_COUNT = 10000
TEST_SAMPLE_COUNT = 2000

# Power-control problem
POWER_CANDIDATES = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
NOISE_POWER = 1e-6
EPSILON = 1e-30
RANDOM_SEED = 42

# Derived dimensions
INPUT_DIM = K * K
NUM_POWER_CANDIDATES = len(POWER_CANDIDATES)
OUTPUT_DIM = K * NUM_POWER_CANDIDATES
NUM_ACTIONS = NUM_POWER_CANDIDATES ** K

# Artifact locations
DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")
