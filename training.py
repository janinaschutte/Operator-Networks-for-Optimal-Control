"""Fresh Adam training followed by full-data L-BFGS, with validation selection."""

import math

import numpy as np
import torch

from networks import AdjointNet


BATCH_SIZE = 16


def checkpoint(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


@torch.no_grad()
def validation_loss(model, inputs, targets, device):
    """Mean physical discrete spatial L2 squared, used for checkpoint selection."""
    model.eval()
    total = 0.
    h = 1. / (inputs.shape[-1] + 1)
    for start in range(0, len(inputs), BATCH_SIZE):
        stop = start + BATCH_SIZE
        error = model.physical(model(inputs[start:stop].to(device))) - targets[start:stop].to(device)
        total += float((error.flatten(1).square().sum(dim=1) * h * h).sum())
    value = total / len(inputs)
    if not math.isfinite(value):
        raise FloatingPointError("Nonfinite validation loss")
    return value


def train(inputs, targets, validation_inputs, validation_targets, *, stages, parameters, seed,
          device, epochs=30000, lbfgs_steps=100):
    """Train from scratch. Arrays have shapes (K,C,N,N) and (K,1,N,N).

    The objective is mean((network(input) - standardized_target)**2).
    All normalization uses training samples only. Validation uses physical
    L2 squared and selects one checkpoint over both optimizer phases.
    """
    inputs, targets, validation_inputs, validation_targets = [
        torch.as_tensor(array, dtype=torch.float32).detach().cpu()
        for array in (inputs, targets, validation_inputs, validation_targets)
    ]
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed + 1)
    model = AdjointNet(inputs.shape[1], stages, parameters)
    model.fit_normalization(inputs, targets)
    standardized_targets = (targets - model.output_mean) / model.output_std
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=.5, patience=20, threshold=0.,
        threshold_mode="abs", min_lr=1e-6,
    )
    history = dict(epochs=[], train=[], val=[], learning_rates=[], phase=[],
                   phase_iteration=[], best_epoch=0, best_val=float("inf"))
    wait = 0

    def record(phase, iteration, training, validation, learning_rate):
        nonlocal best_state, wait
        progress = len(history["epochs"]) + 1
        for name, value in (("epochs", progress), ("train", training), ("val", validation),
                            ("learning_rates", learning_rate), ("phase", phase),
                            ("phase_iteration", iteration)):
            history[name].append(value)
        if validation < history["best_val"]:
            best_state, wait = checkpoint(model), 0
            history.update(best_epoch=progress, best_val=validation,
                           best_phase=phase, best_phase_iteration=iteration)
        else:
            wait += 1
        if iteration == 1 or iteration % 25 == 0:
            print(f"{phase} {iteration}: MSE {training:.4e}, "
                  f"validation L2^2 {validation:.4e}, lr {learning_rate:.1e}", flush=True)

    best_state = None
    for epoch in range(1, epochs + 1):
        learning_rate = float(optimizer.param_groups[0]["lr"])
        model.train()
        total = 0.
        for indices in torch.randperm(len(inputs), generator=generator).split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            loss = (model(inputs[indices].to(device)) - standardized_targets[indices].to(device)).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(indices)
        value = validation_loss(model, validation_inputs, validation_targets, device)
        record("adam", epoch, total / len(inputs), value, learning_rate)
        scheduler.step(value)
        if wait >= 3000:
            break

    # L-BFGS starts from the best Adam model, with the normalization frozen.
    model.load_state_dict(best_state)
    del optimizer, scheduler
    optimizer = torch.optim.LBFGS(
        model.parameters(), lr=1., max_iter=1, history_size=10,
        line_search_fn="strong_wolfe", tolerance_grad=1e-10, tolerance_change=1e-12,
    )
    history["adam_epochs"] = len(history["epochs"])
    history["lbfgs"] = dict(steps=0, function_evaluations=0, stop_reason="step_budget")
    wait = 0
    model.eval()

    def objective(backward):
        """Microbatches give the same full-data objective and gradient."""
        total = torch.zeros((), device=device) if backward else 0.
        for start in range(0, len(inputs), BATCH_SIZE):
            stop = min(start + BATCH_SIZE, len(inputs))
            loss = (model(inputs[start:stop].to(device)) - standardized_targets[start:stop].to(device)).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite L-BFGS objective")
            if backward:
                loss = loss * ((stop - start) / len(inputs))
                loss.backward()
                total += loss.detach()
            else:
                total += float(loss) * ((stop - start) / len(inputs))
        return total

    def closure():
        history["lbfgs"]["function_evaluations"] += 1
        optimizer.zero_grad(set_to_none=True)
        value = objective(backward=True)
        if not all(torch.isfinite(parameter.grad).all() for parameter in model.parameters()):
            raise FloatingPointError("Nonfinite L-BFGS gradient")
        return value

    with torch.no_grad():
        previous_loss = float(objective(backward=False))
    trainable = list(model.parameters())
    for iteration in range(1, lbfgs_steps + 1):
        before = [parameter.detach().clone() for parameter in trainable]
        optimizer.step(closure)
        difference = float(torch.stack([
            (parameter.detach() - old).abs().max() for parameter, old in zip(trainable, before)
        ]).max())
        if not math.isfinite(difference):
            raise FloatingPointError("Nonfinite L-BFGS parameters")
        if difference == 0.:
            gradient = float(torch.stack([parameter.grad.detach().abs().max() for parameter in trainable]).max())
            history["lbfgs"]["stop_reason"] = "gradient_tolerance" if gradient <= 1e-10 else "no_parameter_change"
            break
        with torch.no_grad():
            training = float(objective(backward=False))
        value = validation_loss(model, validation_inputs, validation_targets, device)
        record("lbfgs", iteration, training, value, 1.)
        history["lbfgs"]["steps"] += 1
        if wait >= 20:
            history["lbfgs"]["stop_reason"] = "validation_patience"
            break
        if difference <= 1e-12:
            history["lbfgs"]["stop_reason"] = "parameter_tolerance"
            break
        if abs(previous_loss - training) <= 1e-12:
            history["lbfgs"]["stop_reason"] = "loss_tolerance"
            break
        previous_loss = training
    model.load_state_dict(best_state)
    model.eval()
    optimizer.zero_grad(set_to_none=True)
    print(f"Selected {history['best_phase']} {history['best_phase_iteration']}: "
          f"validation L2^2 {history['best_val']:.4e}", flush=True)
    return model, history


@torch.no_grad()
def predict(model, inputs):
    """Return physical terminal adjoints as a (K,1,N,N) NumPy array."""
    model.eval()
    device = next(model.parameters()).device
    inputs = torch.as_tensor(inputs, dtype=torch.float32)
    return np.concatenate([
        model.physical(model(batch.to(device))).cpu().numpy()
        for batch in inputs.split(BATCH_SIZE)
    ])
