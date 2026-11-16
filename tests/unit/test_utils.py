import random

import numpy as np
import torch

from medcal.utils import get_git_commit, seed_everything


def test_seed_everything_repeats_python_numpy_and_torch():
    seed_everything(123)
    first = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    seed_everything(123)
    second = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    assert first == second


def test_get_git_commit_returns_a_string():
    assert isinstance(get_git_commit(), str)
