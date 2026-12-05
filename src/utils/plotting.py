"""
Plotting utilities for generating publication-quality figures.
"""
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving figures
import matplotlib.pyplot as plt
import numpy as np
import os

# Set consistent style
plt.rcParams.update({
    'figure.figsize': (10, 6),
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 150,
    'savefig.bbox': 'tight',
})


def save_figure(fig, filename: str, figures_dir: str = "results/figures"):
    """Save a matplotlib figure to disk."""
    os.makedirs(figures_dir, exist_ok=True)
    filepath = os.path.join(figures_dir, filename)
    fig.savefig(filepath, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f"[Plot] Saved: {filepath}")
    return filepath


def plot_distribution(data, title: str, xlabel: str, ylabel: str = "Frequency",
                      filename: str = "distribution.png", figures_dir: str = "results/figures",
                      bins: int = 30, log_y: bool = False):
    """Plot and save a histogram distribution."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(data, bins=bins, edgecolor='black', alpha=0.7, color='steelblue')
    ax.set_title(title, fontweight='bold')
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if log_y:
        ax.set_yscale('log')
    ax.grid(axis='y', alpha=0.3)
    return save_figure(fig, filename, figures_dir)


def plot_bar_comparison(labels, values, title: str, xlabel: str, ylabel: str,
                        filename: str = "comparison.png", figures_dir: str = "results/figures",
                        colors=None, yerr=None):
    """Plot a bar chart comparing methods/categories."""
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(labels))
    if colors is None:
        colors = plt.cm.Set2(np.linspace(0, 1, len(labels)))
    bars = ax.bar(x, values, color=colors, edgecolor='black', alpha=0.8, yerr=yerr, capsize=5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_title(title, fontweight='bold')
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis='y', alpha=0.3)
    # Add value labels on bars
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                f'{val:.4f}', ha='center', va='bottom', fontsize=9)
    return save_figure(fig, filename, figures_dir)


def plot_line_chart(x_data, y_data_dict: dict, title: str, xlabel: str, ylabel: str,
                    filename: str = "line_chart.png", figures_dir: str = "results/figures"):
    """Plot multiple lines on one chart. y_data_dict: {label: y_values}."""
    fig, ax = plt.subplots(figsize=(10, 6))
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p']
    colors_list = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c']
    for i, (label, y_vals) in enumerate(y_data_dict.items()):
        ax.plot(x_data[:len(y_vals)], y_vals,
                marker=markers[i % len(markers)],
                color=colors_list[i % len(colors_list)],
                label=label, linewidth=2, markersize=7)
    ax.set_title(title, fontweight='bold')
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(alpha=0.3)
    return save_figure(fig, filename, figures_dir)


def plot_spread_over_time(spread_data: dict, title: str,
                          filename: str = "spread_over_time.png",
                          figures_dir: str = "results/figures"):
    """Plot cumulative spread over simulation timesteps."""
    fig, ax = plt.subplots(figsize=(10, 6))
    colors_list = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']
    for i, (label, timesteps) in enumerate(spread_data.items()):
        ax.plot(range(len(timesteps)), timesteps,
                color=colors_list[i % len(colors_list)],
                label=label, linewidth=2)
    ax.set_title(title, fontweight='bold')
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Cumulative Activated Nodes")
    ax.legend()
    ax.grid(alpha=0.3)
    return save_figure(fig, filename, figures_dir)
