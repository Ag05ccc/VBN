"""Plotting helpers for simulation evaluation outputs."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def plot_jsbsim_results(
    *,
    trajectory: list[Any],
    valid: list[dict[str, Any]],
    errors: np.ndarray,
    mosaic: Any,
    alt_ft: float,
    fov_deg: float,
    output_path: str | Path = "results/08_jsbsim_results.png",
    show_error_window: bool = True,
) -> Path:
    """Save the JSBSim evaluation summary plot and optionally show the error graph."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.gridspec as gridspec
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(exist_ok=True)

    fig = plt.figure(figsize=(20, 14))
    fig.suptitle(
        f"JSBSim Integration - {alt_ft:.0f} ft AGL  |  "
        f"FOV={fov_deg:.0f} deg  |  {len(valid)} frames matched",
        fontsize=13,
    )
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.38, wspace=0.32)

    ax1 = fig.add_subplot(gs[:, 0])
    ax1.imshow(mosaic.image, origin="upper",
               extent=[0, mosaic.width, mosaic.height, 0])

    true_lats = [state.lat for state in trajectory]
    true_lons = [state.lon for state in trajectory]
    true_px = [mosaic.latlon_to_pixel(lat, lon) for lat, lon in zip(true_lats, true_lons)]
    true_xs = [point[0] for point in true_px]
    true_ys = [point[1] for point in true_px]
    ax1.plot(true_xs, true_ys, "w-", linewidth=1.0, alpha=0.6, label="True path")

    est_px = [mosaic.latlon_to_pixel(record["est_lat"], record["est_lon"]) for record in valid]
    est_xs = np.array([point[0] for point in est_px])
    est_ys = np.array([point[1] for point in est_px])
    sc = ax1.scatter(
        est_xs,
        est_ys,
        c=errors,
        cmap="RdYlGn_r",
        vmin=0,
        vmax=max(500, np.percentile(errors, 95)),
        s=10,
        alpha=0.8,
        zorder=3,
    )
    plt.colorbar(sc, ax=ax1, label="Position error (m)", fraction=0.03)
    ax1.set_title("Flight Path + Estimated Positions", fontsize=9)
    ax1.legend(fontsize=8)

    ax2 = fig.add_subplot(gs[0, 1])
    t_vals = [record["t_sec"] for record in valid]
    ax2.plot(t_vals, errors, color="steelblue", linewidth=0.8, alpha=0.8)
    ax2.axhline(np.percentile(errors, 50), color="orange", linestyle="--",
                label=f"CEP50={np.percentile(errors, 50):.0f}m")
    ax2.axhline(np.percentile(errors, 90), color="red", linestyle="--",
                label=f"CEP90={np.percentile(errors, 90):.0f}m")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Position error (m)")
    ax2.set_title("Position Error vs Time")
    ax2.legend(fontsize=8)
    ax2.grid(True, linestyle="--", alpha=0.4)

    ax3 = fig.add_subplot(gs[0, 2])
    sorted_err = np.sort(errors)
    cdf = np.arange(1, len(sorted_err) + 1) / len(sorted_err)
    ax3.plot(sorted_err, cdf * 100, color="purple", linewidth=2)
    for pct, col in [(50, "orange"), (90, "red"), (95, "darkred")]:
        val = np.percentile(errors, pct)
        ax3.axvline(val, color=col, linestyle="--", linewidth=1,
                    label=f"CEP{pct}={val:.0f}m")
    ax3.set_xlabel("Position error (m)")
    ax3.set_ylabel("Cumulative % of frames")
    ax3.set_title("Error CDF")
    ax3.legend(fontsize=8)
    ax3.grid(True, linestyle="--", alpha=0.4)
    ax3.set_ylim(0, 100)

    ax4 = fig.add_subplot(gs[1, 1], polar=True)
    headings_rad = np.radians([record["heading"] for record in valid])
    ax4.scatter(
        headings_rad,
        errors,
        c=errors,
        cmap="RdYlGn_r",
        vmin=0,
        vmax=max(500, np.percentile(errors, 95)),
        s=8,
        alpha=0.7,
    )
    ax4.set_title("Error vs Heading", fontsize=9, pad=15)
    ax4.set_theta_zero_location("N")
    ax4.set_theta_direction(-1)

    ax5 = fig.add_subplot(gs[1, 2])
    alts = [record["alt_m"] for record in valid]
    pitches = [record["pitch"] for record in valid]
    rolls = [record["roll"] for record in valid]
    l1, = ax5.plot(t_vals, alts, color="steelblue", linewidth=1.2, label="Alt (m AGL)")
    ax5b = ax5.twinx()
    l2, = ax5b.plot(t_vals, pitches, color="darkorange", linewidth=0.8, alpha=0.8, label="Pitch (deg)")
    l3, = ax5b.plot(t_vals, rolls, color="seagreen", linewidth=0.8, alpha=0.8, label="Roll (deg)")
    ax5.set_xlabel("Time (s)")
    ax5.set_ylabel("Altitude (m AGL)", color="steelblue")
    ax5b.set_ylabel("Attitude (deg)")
    ax5.set_title("Altitude & Attitude")
    ax5.legend(handles=[l1, l2, l3], fontsize=8, loc="upper right")
    ax5.grid(True, linestyle="--", alpha=0.4)

    stats_text = (
        f"Frames:   {len(valid)}\n"
        f"Alt AGL:  {alt_ft * 0.3048:.0f} m\n"
        f"FOV:      {fov_deg:.0f} deg\n"
        f"Mean err: {errors.mean():.1f} m\n"
        f"CEP50:    {np.percentile(errors, 50):.1f} m\n"
        f"CEP90:    {np.percentile(errors, 90):.1f} m\n"
        f"<100m:    {(errors < 100).mean() * 100:.1f}%\n"
        f"<300m:    {(errors < 300).mean() * 100:.1f}%"
    )
    fig.text(
        0.99,
        0.01,
        stats_text,
        fontsize=8.5,
        family="monospace",
        verticalalignment="bottom",
        horizontalalignment="right",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
    )

    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved -> %s", output_path)

    if show_error_window:
        show_error_graph(errors)
    return output_path


def show_error_graph(errors: np.ndarray) -> None:
    """Show a blocking OpenCV error-over-time graph."""
    import cv2

    graph_w, graph_h = 1200, 500
    graph = np.zeros((graph_h, graph_w, 3), dtype=np.uint8)

    if len(errors) > 1:
        max_err = max(500, errors.max() * 1.1)
        for thresh, color, label in [(100, (0, 180, 0), "100m"),
                                      (300, (0, 180, 180), "300m")]:
            y = int(graph_h - 30 - (thresh / max_err) * (graph_h - 60))
            if 20 < y < graph_h - 10:
                cv2.line(graph, (60, y), (graph_w - 10, y), color, 1)
                cv2.putText(graph, label, (10, y + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        for val in range(0, int(max_err) + 1, 200):
            y = int(graph_h - 30 - (val / max_err) * (graph_h - 60))
            if 20 < y < graph_h - 10:
                cv2.putText(graph, f"{val}", (10, y + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (100, 100, 100), 1)
                cv2.line(graph, (60, y), (graph_w - 10, y), (40, 40, 40), 1)

        n = len(errors)
        for j in range(1, n):
            x1 = int(60 + (j - 1) / max(1, n - 1) * (graph_w - 80))
            x2 = int(60 + j / max(1, n - 1) * (graph_w - 80))
            y1 = int(graph_h - 30 - (errors[j - 1] / max_err) * (graph_h - 60))
            y2 = int(graph_h - 30 - (errors[j] / max_err) * (graph_h - 60))
            y1 = max(5, min(graph_h - 5, y1))
            y2 = max(5, min(graph_h - 5, y2))
            error = errors[j]
            color = (0, 255, 0) if error < 100 else (0, 200, 255) if error < 300 else (0, 0, 255)
            cv2.line(graph, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

        stats = [
            f"Frames: {len(errors)}",
            f"Mean:   {errors.mean():.1f} m",
            f"CEP50:  {np.percentile(errors, 50):.1f} m",
            f"CEP90:  {np.percentile(errors, 90):.1f} m",
            f"<100m:  {(errors < 100).mean() * 100:.1f}%",
            f"<300m:  {(errors < 300).mean() * 100:.1f}%",
        ]
        for si, stat in enumerate(stats):
            cv2.putText(graph, stat, (graph_w - 220, 30 + si * 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)

    cv2.putText(graph, "Position Error (m) Over Time", (graph_w // 2 - 180, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(graph, "Press any key to close", (graph_w // 2 - 100, graph_h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1)

    cv2.imshow("Error Over Time", graph)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
