#!/usr/bin/env python3
"""Analyze moving footage with optical-flow & RANSAC planar homography to recommend the best 3D Word Combo."""

import argparse
import json
from pathlib import Path
try:
    import cv2
except ImportError:
    cv2 = None
import numpy as np


def analyze_clip(video_path: Path) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dur = total / fps

    step = max(1, total // 45)
    prev_gray = None
    floor_inliers, wall_inliers, edge_strengths, motion_mags = [], [], [], []

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            small = cv2.resize(frame, (360, int(360 * h / max(1, w))))
            sh, sw = small.shape[:2]
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

            edges = cv2.Canny(gray[sh // 2:, :], 60, 150)
            lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=35, minLineLength=40, maxLineGap=10)
            edge_strengths.append(0 if lines is None else len(lines))

            if prev_gray is not None:
                # Floor region (bottom 45%)
                f_mask = np.zeros_like(gray)
                f_mask[int(sh * 0.55):, :] = 255
                pts0 = cv2.goodFeaturesToTrack(prev_gray, maxCorners=120, qualityLevel=0.01, minDistance=7, mask=f_mask)
                if pts0 is not None and len(pts0) >= 8:
                    pts1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts0, None)
                    g0, g1 = pts0[st == 1], pts1[st == 1]
                    if len(g0) >= 6:
                        _, inl = cv2.findHomography(g0, g1, cv2.RANSAC, 3.0)
                        floor_inliers.append(float(np.mean(inl)) if inl is not None else 0.0)
                        motion_mags.append(float(np.linalg.norm(g1 - g0, axis=1).mean()))

                # Wall region (upper-mid 20%..60%)
                w_mask = np.zeros_like(gray)
                w_mask[int(sh * 0.20):int(sh * 0.60), :] = 255
                wpts0 = cv2.goodFeaturesToTrack(prev_gray, maxCorners=120, qualityLevel=0.01, minDistance=7, mask=w_mask)
                if wpts0 is not None and len(wpts0) >= 8:
                    wpts1, wst, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, wpts0, None)
                    wg0, wg1 = wpts0[wst == 1], wpts1[wst == 1]
                    if len(wg0) >= 6:
                        _, winl = cv2.findHomography(wg0, wg1, cv2.RANSAC, 3.0)
                        wall_inliers.append(float(np.mean(winl)) if winl is not None else 0.0)
            prev_gray = gray
        idx += 1

    cap.release()

    floor_score = round(float(np.mean(floor_inliers)) * 100, 1) if floor_inliers else 35.0
    wall_score = round(float(np.mean(wall_inliers)) * 100, 1) if wall_inliers else 35.0
    rail_lines = float(np.mean(edge_strengths)) if edge_strengths else 0.0
    avg_motion = round(float(np.mean(motion_mags)), 2) if motion_mags else 0.0

    fits = []
    if floor_score >= 58:
        fits.append("fall-rise-slide")
    if rail_lines >= 4.0 and floor_score >= 50:
        fits.append("edge-rail-path")
    if wall_score >= 60:
        fits.append("fall-wall-slide")
    fits.append("behind-the-head")

    return {
        "video": str(video_path),
        "resolution": f"{w}x{h}",
        "fps": round(fps, 2),
        "durationSec": round(dur, 2),
        "floorPlaneStability": floor_score,
        "wallPlaneStability": wall_score,
        "perspectiveLineCount": round(rail_lines, 1),
        "avgCameraMotionPx": avg_motion,
        "recommendedCombo": fits[0],
        "compatibleCombos": fits,
    }


def main():
    p = argparse.ArgumentParser(description="Check raw footage suitability for Tracked 3D Words combos.")
    p.add_argument("video", help="Path to raw.mp4")
    p.add_argument("--json-out", default=None)
    args = p.parse_args()
    report = analyze_clip(Path(args.video).resolve())
    print(json.dumps(report, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
