"""Run the experiments in the numerical section of the paper."""
import argparse
import json
from pathlib import Path

PROBLEMS = ("rectangle", "interface", "affine")
STAGES = (1, 2, 3, 5, 7)
# Original two-input parameter counts: these caps reproduce the paper's widths.
PAPER_PARAMETERS = {1: 1_925_313, 2: 2_005_953, 3: 1_922_650,
                    5: 1_883_428, 7: 1_892_188}


def relative_errors(prediction, reference):
    import numpy as np
    prediction = np.asarray(prediction, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    difference = (prediction - reference).reshape(len(reference), -1)
    reference = reference.reshape(len(reference), -1)
    return (np.linalg.norm(difference, axis=1) / np.linalg.norm(reference, axis=1)).tolist()


def train_one(root, problem, repeat, stages, device, parameters=None):
    import numpy as np
    import torch
    from training import predict, train

    directory = root / problem / f"repeat_{repeat:02d}" / f"stages_{stages}"
    if directory.exists():
        raise FileExistsError(f"{directory}: choose a new --output directory to retrain")
    with np.load(root / "data" / problem / f"repeat_{repeat:02d}.npz") as saved:
        data = dict(saved)
    directory.mkdir(parents=True)
    budget = PAPER_PARAMETERS[stages] if parameters is None else parameters
    model, history = train(
        data["train_inputs"], data["train_phi"],
        data["validation_inputs"], data["validation_phi"],
        stages=stages, parameters=budget, seed=41 + repeat, device=device,
    )
    metrics = {"problem": problem, "repeat": repeat, "stages": stages,
               "parameters": sum(parameter.numel() for parameter in model.parameters()),
               "parameter_budget": budget, "width": model.width}
    # Figure 4 uses the original evaluation on the training GPU.
    if problem == "interface":
        with np.load(root / "data" / problem / "test.npz") as test:
            metrics["test_errors_gpu"] = relative_errors(predict(model, test["inputs"]), test["phi"])
    # Architecture selection in the paper uses relative validation errors on CPU.
    model.cpu()
    metrics["validation_errors"] = relative_errors(
        predict(model, data["validation_inputs"]), data["validation_phi"])
    torch.save({"stages": stages, "in_channels": data["train_inputs"].shape[1],
                "parameter_budget": budget,
                "state_dict": model.state_dict()}, directory / "model.pt")
    (directory / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Finished {problem}, repeat {repeat}, {stages} stage(s)", flush=True)


def evaluate(root):
    import numpy as np
    import torch
    from networks import AdjointNet
    from problem_plot import plot_problems
    from report import generate, load_results, select_stages
    from training import predict

    records = load_results(root)
    selected = select_stages(records)
    # Test data have no role in selecting the architecture.
    for record in records:
        problem, repeat, stages = record["problem"], record["repeat"], record["stages"]
        if stages not in (1, selected[problem]):
            continue
        directory = root / problem / f"repeat_{repeat:02d}" / f"stages_{stages}"
        saved = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
        model = AdjointNet(saved["in_channels"], saved["stages"], saved["parameter_budget"])
        model.load_state_dict(saved["state_dict"])
        with np.load(root / "data" / problem / "test.npz") as test:
            record["test_errors"] = relative_errors(predict(model, test["inputs"]), test["phi"])
        (directory / "metrics.json").write_text(json.dumps(record, indent=2) + "\n")
    generate(root / "figures", records)
    plot_problems(Path(__file__).parent / "published" / "examples.npz", root / "figures" / "problems.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--output", type=Path, default=Path("results"))
    commands.add_parser("figures", parents=[common], help="Recreate the published table and figures")
    preparation = commands.add_parser("data", parents=[common], help="Generate all reference data")
    preparation.add_argument("--problem", choices=PROBLEMS)
    training = commands.add_parser("train", parents=[common], help="Train one model on a CUDA GPU")
    training.add_argument("--problem", choices=PROBLEMS, required=True)
    training.add_argument("--repeat", type=int, choices=range(1, 6), required=True)
    training.add_argument("--stages", type=int, choices=STAGES, required=True)
    training.add_argument("--parameters", type=int, help="Trainable parameter cap; default: paper configuration")
    commands.add_parser("evaluate", parents=[common], help="Select architectures and evaluate new results")
    full = commands.add_parser("all", parents=[common], help="Generate data, train all 75 models, and evaluate")
    full.add_argument("--parameters", type=int, help="Common trainable parameter cap; default: paper configuration")
    args = parser.parse_args()
    if args.command in ("train", "all") and args.parameters is not None:
        from networks import width_for_budget
        channels = 1 if args.command == "train" and args.problem == "rectangle" else 2
        for stages in (args.stages,) if args.command == "train" else STAGES:
            width_for_budget(channels, stages, args.parameters)
    if args.command == "figures":
        from report import generate
        from problem_plot import plot_problems
        published = Path(__file__).parent / "published"
        records = json.loads((published / "metrics.json").read_text())["records"]
        generate(args.output / "figures", records)
        plot_problems(published / "examples.npz", args.output / "figures" / "problems.png")
        return
    import torch
    torch.set_num_threads(4)
    if args.command in ("train", "all") and not torch.cuda.is_available():
        raise RuntimeError("The paper's training runs require a CUDA GPU; figures and data run on CPU.")
    if args.command in ("data", "all"):
        from data import prepare
        problems = PROBLEMS if args.command == "all" or args.problem is None else (args.problem,)
        for problem in problems:
            prepare(problem, args.output / "data" / problem)
    if args.command == "train":
        train_one(args.output, args.problem, args.repeat, args.stages, "cuda", args.parameters)
    if args.command == "all":
        for problem in PROBLEMS:
            for repeat in range(1, 6):
                for stages in STAGES:
                    train_one(args.output, problem, repeat, stages, "cuda", args.parameters)
    if args.command in ("evaluate", "all"):
        evaluate(args.output)


if __name__ == "__main__":
    main()
