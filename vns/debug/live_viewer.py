"""OpenCV live visualization for VNS simulation runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


class LiveViewer:
    """Owns the live OpenCV windows used by the simulation script."""

    def __init__(self, viz_w: int = 300, viz_h: int = 300, delay_s: float = 0.5) -> None:
        import cv2

        self.viz_w = viz_w
        self.viz_h = viz_h
        self.delay_s = delay_s
        self.error_history: list[float] = []
        self.time_history: list[float] = []

        cv2.namedWindow("VNS Live", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("VNS Live", viz_w * 3, viz_h + 160 + viz_h // 2)

    def update(
        self,
        *,
        frame: Any,
        db: Any,
        best: dict | None,
        matches: list[dict],
        mosaic: Any,
        state: Any,
        error_m: float | None,
        frame_idx: int,
        total_frames: int,
        gate: Any | None,
        status: str,
        waypoints: list[tuple[float, float]],
        crop_meta: dict | None,
        dist_traveled_m: float,
        total_route_m: float,
        fps: float,
    ) -> bool:
        """Render one live frame. Returns False when the user asks to stop."""
        import cv2

        if error_m is not None:
            self.error_history.append(error_m)
            self.time_history.append(state.t_sec)

        viz = build_viz_frame(
            frame,
            db,
            best,
            matches,
            mosaic,
            state,
            error_m,
            frame_idx,
            total_frames,
            self.viz_w,
            self.viz_h,
            gate=gate,
            status=status,
            waypoints=waypoints,
            error_history=self.error_history,
            time_history=self.time_history,
            crop_meta=crop_meta,
            dist_traveled_m=dist_traveled_m,
            total_route_m=total_route_m,
            fps=fps,
        )
        cv2.imshow("VNS Live", viz)
        key = cv2.waitKey(max(1, int(self.delay_s * 1000))) & 0xFF
        return key != ord("q")

    def show_crash(self, error: Exception) -> None:
        """Show a blocking crash message in the live window."""
        import cv2

        err_img = np.zeros((200, 600, 3), dtype=np.uint8)
        cv2.putText(err_img, "CRASHED", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 255), 3)
        cv2.putText(err_img, str(error)[:80], (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(err_img, "Press any key to exit", (20, 170),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 1)
        cv2.imshow("VNS Live", err_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def show_final_summary(
        self,
        *,
        results: list[dict | None],
        skipped: int,
        last_frame: Any | None,
        db: Any,
        mosaic: Any,
        trajectory: list[Any],
        gate: Any | None,
        waypoints: list[tuple[float, float]],
    ) -> None:
        """Show a blocking final route-complete summary."""
        import cv2

        valid_so_far = [r for r in results if r is not None]
        if not valid_so_far or last_frame is None or not trajectory:
            return

        errs = np.array([r["error_m"] for r in valid_so_far])
        last_state = trajectory[-1]
        final_viz = build_viz_frame(
            last_frame,
            db,
            None,
            [],
            mosaic,
            last_state,
            None,
            len(trajectory) - 1,
            len(trajectory),
            self.viz_w,
            self.viz_h,
            gate=gate,
            status="DONE",
            waypoints=waypoints,
            error_history=self.error_history,
            time_history=self.time_history,
            crop_meta=None,
        )

        overlay = final_viz.copy()
        h, w = overlay.shape[:2]
        box_h = 220
        box_y = h // 2 - box_h // 2
        sub = overlay[box_y:box_y + box_h, w // 4:3 * w // 4]
        overlay[box_y:box_y + box_h, w // 4:3 * w // 4] = (sub * 0.3).astype(np.uint8)

        cx = w // 2
        cv2.putText(overlay, "ROUTE COMPLETE", (cx - 160, box_y + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        lines = [
            f"Frames: {len(valid_so_far)} matched, {skipped} skipped",
            f"Mean error:  {errs.mean():.1f} m",
            f"CEP50:       {np.percentile(errs, 50):.1f} m",
            f"CEP90:       {np.percentile(errs, 90):.1f} m",
            f"< 100m:      {(errs < 100).mean() * 100:.1f}%",
            f"< 300m:      {(errs < 300).mean() * 100:.1f}%",
            "",
            "Press any key for final graph...",
        ]
        for li, txt in enumerate(lines):
            cv2.putText(overlay, txt, (w // 4 + 20, box_y + 65 + li * 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
        cv2.imshow("VNS Live", overlay)
        cv2.waitKey(0)


def build_viz_frame(frame, db, best, matches, mosaic, state, error_m,
                    frame_idx, total_frames, viz_w, viz_h, gate=None,
                    status="accepted", waypoints=None,
                    error_history=None, time_history=None,
                    crop_meta=None,
                    dist_traveled_m=0.0, total_route_m=0.0, fps=0.0):
    """Build visualization: top row = 3 panels, middle = info bar, bottom = error graph."""
    import cv2
    import math as _math

    held = best is None

    cam_arr = np.array(frame)
    cam_bgr = cv2.cvtColor(cam_arr, cv2.COLOR_RGB2BGR)
    cam_bgr = cv2.resize(cam_bgr, (viz_w, viz_h), interpolation=cv2.INTER_LINEAR)

    if held:
        tile_img = np.zeros((viz_h, viz_w, 3), dtype=np.uint8)
        cv2.putText(tile_img, "HELD", (viz_w // 2 - 60, viz_h // 2 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 165, 255), 3)
        reason = status.replace("held_", "").upper()
        cv2.putText(tile_img, f"({reason})", (viz_w // 2 - 60, viz_h // 2 + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 1)
        if matches:
            cv2.putText(tile_img, f"FAISS dist: {matches[0]['distance']:.3f}",
                        (10, viz_h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
    else:
        if crop_meta and best["tile_id"] in crop_meta:
            tile_info = crop_meta[best["tile_id"]]
        else:
            tile_info = db.get_tile_by_id(best["tile_id"])
        if tile_info and Path(tile_info["image_path"]).exists():
            tile_img = cv2.imread(tile_info["image_path"])
            tile_img = cv2.resize(tile_img, (viz_w, viz_h), interpolation=cv2.INTER_LINEAR)
        elif best.get("pixel_x") is not None:
            cpx, cpy = int(best["pixel_x"]), int(best["pixel_y"])
            crop_half = 128
            cx0 = max(0, cpx - crop_half)
            cy0 = max(0, cpy - crop_half)
            cx1 = min(mosaic.width, cpx + crop_half)
            cy1 = min(mosaic.height, cpy + crop_half)
            matched_crop = mosaic.image[cy0:cy1, cx0:cx1].copy()
            if matched_crop.size > 0:
                tile_img = cv2.cvtColor(matched_crop, cv2.COLOR_RGB2BGR)
                ch_x = cpx - cx0
                ch_y = cpy - cy0
                cv2.drawMarker(tile_img, (ch_x, ch_y), (0, 0, 255),
                               cv2.MARKER_CROSS, 20, 2)
                tile_img = cv2.resize(tile_img, (viz_w, viz_h), interpolation=cv2.INTER_LINEAR)
            else:
                tile_img = np.zeros((viz_h, viz_w, 3), dtype=np.uint8)
        else:
            tile_img = np.zeros((viz_h, viz_w, 3), dtype=np.uint8)
            cv2.putText(tile_img, "No match", (20, viz_h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    h, w = mosaic.image.shape[:2]
    scale = viz_h / max(h, w)
    mini_w, mini_h = int(w * scale), int(h * scale)
    mini = cv2.resize(
        cv2.cvtColor(mosaic.image, cv2.COLOR_RGB2BGR),
        (mini_w, mini_h), interpolation=cv2.INTER_AREA,
    )
    overview = np.zeros((viz_h, viz_w, 3), dtype=np.uint8)
    oy = (viz_h - mini_h) // 2
    ox = (viz_w - mini_w) // 2
    overview[oy:oy + mini_h, ox:ox + mini_w] = mini

    if waypoints:
        wp_pts = []
        for wlat, wlon in waypoints:
            wpx, wpy = mosaic.latlon_to_pixel(wlat, wlon)
            wp_pts.append((int(wpx * scale) + ox, int(wpy * scale) + oy))
        for j in range(len(wp_pts) - 1):
            cv2.line(overview, wp_pts[j], wp_pts[j + 1], (255, 0, 255), 1, cv2.LINE_AA)
        for j, pt in enumerate(wp_pts):
            cv2.circle(overview, pt, 4, (255, 0, 255), -1)
            cv2.putText(overview, f"W{j}", (pt[0] + 5, pt[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 0, 255), 1)

    fp_m = 2.0 * state.alt_m * _math.tan(_math.radians(30))
    fp_half_px = fp_m / mosaic.gsd_m / 2
    cx_px, cy_px = mosaic.latlon_to_pixel(state.lat, state.lon)
    corners_mosaic = [
        (cx_px - fp_half_px, cy_px - fp_half_px),
        (cx_px + fp_half_px, cy_px - fp_half_px),
        (cx_px + fp_half_px, cy_px + fp_half_px),
        (cx_px - fp_half_px, cy_px + fp_half_px),
    ]
    corners_viz = [(int(x * scale) + ox, int(y * scale) + oy) for x, y in corners_mosaic]
    for j in range(4):
        cv2.line(overview, corners_viz[j], corners_viz[(j + 1) % 4], (255, 255, 255), 1)

    for m in matches[:5]:
        mlat, mlon = m["lat_center"], m["lon_center"]
        mpx, mpy = mosaic.latlon_to_pixel(mlat, mlon)
        mx = int(mpx * scale) + ox
        my = int(mpy * scale) + oy
        rank = m["rank"]
        if rank == 0:
            color = (0, 0, 255)
            radius = 8
        else:
            fade = int(200 - rank * 30)
            color = (0, fade, 255)
            radius = 5
        cv2.circle(overview, (mx, my), radius, color, 1)
        cv2.putText(overview, str(rank + 1), (mx + 6, my - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)

    if gate is not None and gate.position is not None:
        gate_lat, gate_lon = gate.position
        gx, gy = mosaic.latlon_to_pixel(gate_lat, gate_lon)
        px_gate = int(gx * scale) + ox
        py_gate = int(gy * scale) + oy
        radius_m = gate.gate_radius_m(state.t_sec)
        radius_px = int(radius_m / mosaic.gsd_m * scale)
        if radius_px > 0:
            cv2.circle(overview, (px_gate, py_gate), radius_px, (255, 255, 0), 1)

    tx, ty = mosaic.latlon_to_pixel(state.lat, state.lon)
    px_true = int(tx * scale) + ox
    py_true = int(ty * scale) + oy
    cv2.circle(overview, (px_true, py_true), 6, (0, 255, 0), -1)

    if not held:
        ex, ey = mosaic.latlon_to_pixel(best["lat_center"], best["lon_center"])
        px_est = int(ex * scale) + ox
        py_est = int(ey * scale) + oy
        cv2.circle(overview, (px_est, py_est), 6, (0, 0, 255), -1)
        cv2.line(overview, (px_true, py_true), (px_est, py_est), (0, 255, 255), 1)

    cv2.putText(cam_bgr, "Camera Frame", (5, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    if not held:
        if best["tile_id"] >= 0:
            match_label = f"Match (tile {best['tile_id']})"
        else:
            match_label = f"Match ({best['lat_center']:.4f}, {best['lon_center']:.4f})"
        cv2.putText(tile_img, match_label, (5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(overview, "Map", (5, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    cv2.putText(overview, "green=true  red=#1  white=FOV", (5, viz_h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.28, (180, 180, 180), 1)

    top_row = np.hstack([cam_bgr, tile_img, overview])
    total_w = top_row.shape[1]
    bar_h = 80
    bar = np.zeros((bar_h, total_w, 3), dtype=np.uint8)

    if total_route_m > 0:
        pct = min(100, dist_traveled_m / total_route_m * 100)
        dist_str = f"  |  Dist: {dist_traveled_m/1000:.1f}/{total_route_m/1000:.1f} km ({pct:.0f}%)"
    else:
        dist_str = ""
    fps_str = f"  |  {fps:.1f} FPS" if fps > 0 else ""
    line1 = (f"Frame {frame_idx + 1}/{total_frames}  |  t={state.t_sec:.1f}s  |  "
             f"Alt={state.alt_m:.0f}m  Hdg={state.heading_deg:.0f}"
             f"{dist_str}{fps_str}")
    cv2.putText(bar, line1, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    if held:
        cv2.putText(bar, f"HELD - {status}", (10, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)
    else:
        error_color = ((0, 255, 0) if error_m < 100
                       else (0, 200, 255) if error_m < 300
                       else (0, 0, 255))
        line2 = (f"Est: ({best['lat_center']:.5f}, {best['lon_center']:.5f})  |  "
                 f"FAISS dist={best['distance']:.3f}")
        cv2.putText(bar, line2, (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        cv2.putText(bar, f"Error: {error_m:.1f} m", (10, 68),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, error_color, 2)

    top5_text = "  ".join([f"#{m['rank']+1}: {m['distance']:.2f}" for m in matches[:5]])
    cv2.putText(bar, f"Top-5: {top5_text}", (total_w // 2, 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1)

    graph_h = viz_h // 2
    graph = np.zeros((graph_h, total_w, 3), dtype=np.uint8)
    if error_history and len(error_history) > 1:
        max_err = max(500, max(error_history) * 1.1)
        for thresh, color, label in [(100, (0, 100, 0), "100m"),
                                     (300, (0, 100, 100), "300m")]:
            y = int(graph_h - (thresh / max_err) * (graph_h - 20))
            if 10 < y < graph_h - 5:
                cv2.line(graph, (0, y), (total_w, y), color, 1)
                cv2.putText(graph, label, (total_w - 45, y - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)
        n = len(error_history)
        for j in range(1, n):
            x1 = int((j - 1) / max(1, n - 1) * (total_w - 10)) + 5
            x2 = int(j / max(1, n - 1) * (total_w - 10)) + 5
            y1 = int(graph_h - (error_history[j - 1] / max_err) * (graph_h - 20))
            y2 = int(graph_h - (error_history[j] / max_err) * (graph_h - 20))
            y1 = max(2, min(graph_h - 2, y1))
            y2 = max(2, min(graph_h - 2, y2))
            e = error_history[j]
            col = (0, 255, 0) if e < 100 else (0, 200, 255) if e < 300 else (0, 0, 255)
            cv2.line(graph, (x1, y1), (x2, y2), col, 1, cv2.LINE_AA)
        errs_arr = np.array(error_history)
        stats_txt = (f"Mean: {errs_arr.mean():.0f}m  "
                     f"CEP50: {np.percentile(errs_arr, 50):.0f}m  "
                     f"<100m: {(errs_arr < 100).mean() * 100:.0f}%")
        cv2.putText(graph, stats_txt, (10, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    cv2.putText(graph, "Error (m) over time", (total_w // 2 - 60, 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 120, 120), 1)
    return np.vstack([top_row, bar, graph])
