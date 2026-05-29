"""Small visualization helpers for independently generated outputs."""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_scatter_animation(
    frames: list[np.ndarray],
    output_path: Path,
    *,
    x_limits: tuple[float, float],
    y_limits: tuple[float, float],
    title: str,
    fps: int,
    point_color: str = "#1769aa",
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    images = []
    for step, points in enumerate(frames):
        figure, axis = plt.subplots(figsize=(7.2, 5.4))
        axis.scatter(points[:, 0], points[:, 1], s=14, c=point_color, alpha=0.85, linewidths=0)
        axis.set_xlim(*x_limits)
        axis.set_ylim(*y_limits)
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.set_title(f"{title}\nStep {step:03d}", fontsize=13)
        axis.grid(True, alpha=0.2)
        figure.tight_layout()
        figure.canvas.draw()
        rgba = np.asarray(figure.canvas.buffer_rgba())
        images.append(rgba.copy())
        plt.close(figure)
    imageio.mimsave(output_path, images, fps=int(fps))


def save_metric_plot(
    rows: list[dict[str, object]],
    output_path: Path,
    *,
    metric: str,
    title: str,
    include_checked: bool,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    steps = [int(row["step"]) for row in rows]
    ideal = [float(row.get(f"ideal_{metric}", 0.0)) for row in rows]
    linear = [float(row.get(f"linear_{metric}", 0.0)) for row in rows]
    figure, axis = plt.subplots(figsize=(8.0, 4.5))
    axis.plot(steps, ideal, color="black", linewidth=2.0, label="ideal")
    axis.plot(steps, linear, color="blue", linewidth=1.8, label="linear interpolation")
    if include_checked:
        checked = [float(row.get(f"checked_{metric}", 0.0)) for row in rows]
        axis.plot(steps, checked, color="red", linewidth=1.8, label="perturbation guided transition")
    axis.set_xlabel("Step")
    axis.set_ylabel(metric.replace("_", " "))
    axis.set_title(title)
    axis.grid(True, alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
