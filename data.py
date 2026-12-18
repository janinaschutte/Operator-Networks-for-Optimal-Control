"""The published five random draws: 51 training, 13 validation, 100 fixed test."""

import hashlib
from pathlib import Path

import numpy as np

from physics import PROBLEMS, Reference, fields


def sample_parameters(problem, repeat, n=64):
    """Regenerate the original draws, rejecting duplicate rasterized inputs.

    Test seed 7 is shared by all repeats. Development seeds are 107--111.
    Validation is the final 13 of the 64 accepted development fields.
    """
    streams = np.random.SeedSequence([7, 0xADA710]).spawn(3)
    development_stream = np.random.SeedSequence([106 + repeat, 0x7A1A64])
    seen = set()

    def draw(count, stream):
        rng = np.random.default_rng(stream)
        parameters = []
        for _ in range(100 * count):
            if problem == "rectangle":
                mu = rng.uniform(0.25, 0.75, size=2)
            elif problem == "interface":
                mu = rng.uniform([0.30, 0.25, 0.25], [0.70, 0.75, 0.75])
            else:
                mu = np.r_[rng.uniform(0.25, 0.75, size=2),
                           rng.uniform(-1.0, 1.0, size=50)]
            fingerprint = hashlib.sha256(fields(problem, mu, n).tobytes()).digest()
            if fingerprint not in seen:
                seen.add(fingerprint)
                parameters.append(mu)
            if len(parameters) == count:
                return np.stack(parameters)
        raise RuntimeError("Not enough distinct inputs on this spatial grid.")

    test = draw(100, streams[1])
    development = draw(64, development_stream)
    return {"train": development[:51], "validation": development[51:], "test": test}


def prepare(problem, folder, n=64, nt=400):
    """Save reference labels once; all architectures reuse the same files."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    reference = Reference(problem, n, nt)
    configuration = dict(problem=problem, grid_size=n, time_steps=nt)

    def cached(path):
        if not path.exists():
            return False
        with np.load(path) as saved:
            if any(saved[key].item() != value for key, value in configuration.items()):
                raise ValueError(f"{path}: cached problem or discretization does not match")
        return True

    def dataset(parameters):
        inputs, adjoints = [], []
        for index, mu in enumerate(parameters, start=1):
            inputs.append(fields(problem, mu, n))
            adjoints.append(reference.solve(mu))
            print(f"{problem}: reference {index}/{len(parameters)}", flush=True)
        return {"mus": parameters, "inputs": np.stack(inputs), "phi": np.stack(adjoints)}

    for repeat in range(1, 6):
        parameters = sample_parameters(problem, repeat, n)
        test_path = folder / "test.npz"
        if not cached(test_path):
            np.savez_compressed(test_path, **configuration, **dataset(parameters["test"]))
        repeat_path = folder / f"repeat_{repeat:02d}.npz"
        if not cached(repeat_path):
            arrays = {f"{split}_{key}": value
                      for split in ("train", "validation")
                      for key, value in dataset(parameters[split]).items()}
            np.savez_compressed(repeat_path, **configuration, **arrays)
