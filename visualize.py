"""Visualization of tensor structure evolution during training."""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from config import CONFIG


def load_metrics(path: str = None) -> dict:
    """Load saved metrics."""
    if path is None:
        path = os.path.join(CONFIG["save_dir"], "metrics_final.pt")
    return torch.load(path, map_location="cpu", weights_only=False)


def plot_bond_entropy_evolution(metrics: dict, layer_filter: str = None, save_path: str = None):
    """Plot bond entropy vs training step for each layer and bond.

    Args:
        metrics: dict keyed by step, each value is dict keyed by layer name.
        layer_filter: If set, only plot layers containing this substring.
        save_path: If set, save figure to this path.
    """
    steps = sorted(metrics.keys())
    # Get layer names from first step
    layer_names = sorted(metrics[steps[0]].keys())
    if layer_filter:
        layer_names = [n for n in layer_names if layer_filter in n]

    fig, axes = plt.subplots(
        len(layer_names), 1,
        figsize=(12, 3 * len(layer_names)),
        sharex=True,
    )
    if len(layer_names) == 1:
        axes = [axes]

    for ax, name in zip(axes, layer_names):
        n_bonds = len(metrics[steps[0]][name]["bond_metrics"])
        for bond_idx in range(n_bonds):
            entropies = [
                metrics[s][name]["bond_metrics"][bond_idx]["bond_entropy"]
                for s in steps
            ]
            ax.plot(steps, entropies, label=f"bond {bond_idx}", linewidth=1.5)
        ax.set_ylabel("Bond Entropy")
        ax.set_title(name)
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Training Step")
    fig.suptitle("Bond Entropy Evolution", fontsize=14, y=1.01)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved to {save_path}")
    plt.show()


def plot_effective_bond_dim(metrics: dict, layer_filter: str = None, save_path: str = None):
    """Plot effective bond dimension vs training step."""
    steps = sorted(metrics.keys())
    layer_names = sorted(metrics[steps[0]].keys())
    if layer_filter:
        layer_names = [n for n in layer_names if layer_filter in n]

    fig, axes = plt.subplots(
        len(layer_names), 1,
        figsize=(12, 3 * len(layer_names)),
        sharex=True,
    )
    if len(layer_names) == 1:
        axes = [axes]

    for ax, name in zip(axes, layer_names):
        n_bonds = len(metrics[steps[0]][name]["bond_metrics"])
        for bond_idx in range(n_bonds):
            chi_eff = [
                metrics[s][name]["bond_metrics"][bond_idx]["effective_bond_dim"]
                for s in steps
            ]
            ax.plot(steps, chi_eff, label=f"bond {bond_idx}", linewidth=1.5)
        ax.set_ylabel("χ_eff")
        ax.set_title(name)
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Training Step")
    fig.suptitle("Effective Bond Dimension Evolution", fontsize=14, y=1.01)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_spectral_gap(metrics: dict, layer_filter: str = None, save_path: str = None):
    """Plot spectral gap (sigma_1/sigma_2) vs training step."""
    steps = sorted(metrics.keys())
    layer_names = sorted(metrics[steps[0]].keys())
    if layer_filter:
        layer_names = [n for n in layer_names if layer_filter in n]

    fig, axes = plt.subplots(
        len(layer_names), 1,
        figsize=(12, 3 * len(layer_names)),
        sharex=True,
    )
    if len(layer_names) == 1:
        axes = [axes]

    for ax, name in zip(axes, layer_names):
        n_bonds = len(metrics[steps[0]][name]["bond_metrics"])
        for bond_idx in range(n_bonds):
            gaps = [
                metrics[s][name]["bond_metrics"][bond_idx]["spectral_gap"]
                for s in steps
            ]
            ax.plot(steps, gaps, label=f"bond {bond_idx}", linewidth=1.5)
        ax.set_ylabel("σ₁/σ₂")
        ax.set_title(name)
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Training Step")
    fig.suptitle("Spectral Gap Evolution", fontsize=14, y=1.01)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_singular_value_spectrum(
    metrics: dict,
    layer_name: str,
    steps_to_plot: list = None,
    bond_idx: int = 0,
    save_path: str = None,
):
    """Plot singular value spectrum at selected training steps for one layer/bond."""
    all_steps = sorted(metrics.keys())
    if steps_to_plot is None:
        # Pick ~5 evenly spaced steps
        indices = np.linspace(0, len(all_steps) - 1, 5, dtype=int)
        steps_to_plot = [all_steps[i] for i in indices]

    fig, ax = plt.subplots(figsize=(10, 5))
    for s in steps_to_plot:
        sv = metrics[s][layer_name]["singular_values"][bond_idx]
        sv = np.array(sv)
        ax.semilogy(sv / sv[0], label=f"step {s}", linewidth=1.2)

    ax.set_xlabel("Singular Value Index")
    ax.set_ylabel("Normalized σ (log scale)")
    ax.set_title(f"SV Spectrum: {layer_name}, bond {bond_idx}")
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_phase_diagram(
    metrics: dict,
    x_metric: str = "bond_entropy",
    y_metric: str = "spectral_gap",
    bond_idx: int = 0,
    save_path: str = None,
):
    """2D scatter of two order parameters, colored by training step."""
    steps = sorted(metrics.keys())
    layer_names = sorted(metrics[steps[0]].keys())

    fig, ax = plt.subplots(figsize=(10, 8))

    for name in layer_names:
        xs = [metrics[s][name]["bond_metrics"][bond_idx][x_metric] for s in steps]
        ys = [metrics[s][name]["bond_metrics"][bond_idx][y_metric] for s in steps]
        scatter = ax.scatter(xs, ys, c=steps, cmap="viridis", s=10, alpha=0.7)

    ax.set_xlabel(x_metric.replace("_", " ").title())
    ax.set_ylabel(y_metric.replace("_", " ").title())
    ax.set_title(f"Phase Diagram (bond {bond_idx})")
    plt.colorbar(scatter, ax=ax, label="Training Step")
    ax.grid(True, alpha=0.3)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=str, default=None, help="Path to metrics .pt file")
    parser.add_argument("--layer-filter", type=str, default=None)
    parser.add_argument("--save-dir", type=str, default="figures/")
    args = parser.parse_args()

    metrics = load_metrics(args.metrics)
    os.makedirs(args.save_dir, exist_ok=True)

    plot_bond_entropy_evolution(
        metrics, layer_filter=args.layer_filter,
        save_path=os.path.join(args.save_dir, "bond_entropy.png"),
    )
    plot_effective_bond_dim(
        metrics, layer_filter=args.layer_filter,
        save_path=os.path.join(args.save_dir, "effective_bond_dim.png"),
    )
    plot_spectral_gap(
        metrics, layer_filter=args.layer_filter,
        save_path=os.path.join(args.save_dir, "spectral_gap.png"),
    )
