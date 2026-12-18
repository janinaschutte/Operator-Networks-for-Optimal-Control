"""Illustrate the input fields and reference final-time adjoints."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_problems(examples, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 3, figsize=(10, 8), constrained_layout=True)
    with np.load(examples) as data:
        for row, (problem, name) in enumerate((("rectangle", "Moving rectangle"),
                                              ("interface", "Moving interface"),
                                              ("affine", "Smooth affine diffusion"))):
            inputs = data[f"{problem}_inputs"].reshape(-1, 64, 64)
            phi = data[f"{problem}_phi"].reshape(64, 64)
            diffusion = np.ones_like(phi) if problem == "rectangle" else inputs[1]
            for column, (field, title, cmap) in enumerate((
                    (inputs[0], "Target", "gray_r"),
                    (diffusion, "Diffusivity", "viridis"),
                    (phi, "Final-time adjoint", "RdBu_r"))):
                ax = axes[row, column]
                limits = {}
                if column == 2:
                    limits = dict(vmin=-np.abs(field).max(), vmax=np.abs(field).max())
                if problem == "rectangle" and column == 1:
                    limits = dict(vmin=0, vmax=1)
                image = ax.imshow(field.T, origin="lower", extent=(0, 1, 0, 1), cmap=cmap, **limits)
                colorbar = fig.colorbar(image, ax=ax, shrink=.78, pad=.02)
                if problem == "rectangle" and column == 1:
                    colorbar.set_ticks([1])
                ax.set(xticks=[], yticks=[])
                if row == 0:
                    ax.set_title(title, fontsize=12)
                if column == 0:
                    ax.set_ylabel(name, fontsize=11)
    fig.suptitle("Learn input fields → optimal final-time adjoint", fontsize=15)
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot_problems(Path(__file__).parent / "published" / "examples.npz", "figures/problems.png")
