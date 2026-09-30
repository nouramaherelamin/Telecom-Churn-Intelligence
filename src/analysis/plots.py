"""Shared Phase 3 plotting helpers."""
import matplotlib.pyplot as plt

def save_bar(x, y, title, xlabel, ylabel, path):
    fig, ax = plt.subplots()
    ax.bar(x, y)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
