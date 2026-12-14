#!/usr/bin/env python3
"""Render camera-tracked brushed-silver 3D extruded words with sun shadows, dust puffs & person occlusion."""

import argparse
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
try:
    import cv2
except ImportError:
    cv2 = None
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def _load_bold_font(px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in [
        "C:/Windows/Fonts/impact.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/bahnschrift.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
    ]:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, px)
    return ImageFont.load_default()


def render_brushed_silver_word(word: str, canvas_w: int, canvas_h: int, depth_px: int = 22) -> tuple[np.ndarray, np.ndarray]:
    """Return (rgba_word_bgra, shadow_alpha) as numpy arrays."""
    font_size = max(72, int(canvas_w * 0.16))
    font = _load_bold_font(font_size)

    layer = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    bbox = draw.textbbox((0, 0), word, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    if tw > canvas_w * 0.84:
        font_size = max(56, int(font_size * (canvas_w * 0.84) / max(1, tw)))
        font = _load_bold_font(font_size)
        bbox = draw.textbbox((0, 0), word, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]

    tx = (canvas_w - tw) // 2 - bbox[0]
    ty = (canvas_h - th) // 2 - bbox[1]

    # Ground cast shadow
    sh_im = Image.new("L", (canvas_w, canvas_h), 0)
    sh_draw = ImageDraw.Draw(sh_im)
    sh_draw.text((tx + 24, ty + int(th * 0.42)), word, font=font, fill=165)
    sh_im = sh_im.filter(ImageFilter.GaussianBlur(18))

    # 3D metallic extrusion stack (back-to-front dark gunmetal -> silver bevel)
    for d in range(depth_px, 0, -1):
        shade = int(52 + 115 * (1.0 - d / depth_px))
        draw.text((tx + int(d * 0.55), ty + d), word, font=font, fill=(shade, shade + 4, shade + 10, 255))

    # Brushed-silver front face with anisotropic horizontal sheen
    face_mask = Image.new("L", (canvas_w, canvas_h), 0)
    ImageDraw.Draw(face_mask).text((tx, ty), word, font=font, fill=255)
    m_np = np.array(face_mask, dtype=np.float32) / 255.0

    yy = np.linspace(0.0, 1.0, canvas_h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, canvas_w, dtype=np.float32)[None, :]
    rng = np.random.default_rng(77)
    brush = rng.normal(0.0, 6.5, size=(canvas_h, 1)).astype(np.float32)
    grad = 248.0 - 72.0 * yy + 28.0 * np.sin((xx * 3.2 + yy * 1.4) * math.pi) + brush
    silver = np.clip(grad, 150, 255).astype(np.uint8)
    spec_rim = Image.fromarray((m_np * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3))
    rim_np = np.clip(np.array(spec_rim, dtype=np.float32) - m_np * 255.0, 0, 255)

    out_np = np.array(layer, dtype=np.float32)
    mask3 = m_np[..., None]
    face_rgb = np.stack([silver, silver, np.clip(silver.astype(np.int16) + 5, 0, 255).astype(np.uint8)], axis=-1).astype(np.float32)
    out_np[..., :3] = out_np[..., :3] * (1.0 - mask3) + face_rgb * mask3
    out_np[..., :3] = np.clip(out_np[..., :3] + rim_np[..., None] * 0.9, 0, 255)
    out_np[..., 3] = np.maximum(out_np[..., 3], m_np * 255.0)

    # Convert RGBA -> BGRA for OpenCV
    bgra = out_np.astype(np.uint8)[..., [2, 1, 0, 3]]
    return bgra, np.array(sh_im, dtype=np.float32) / 255.0


def solve_camera_shifts(video_path: Path) -> list[tuple[float, float, float]]:
    """Track planar ground/scene translation & scale (dx, dy, scale) across frames."""
    cap = cv2.VideoCapture(str(video_path))
    shifts = [(0.0, 0.0, 1.0)]
    ok, prev = cap.read()
    if not ok:
        cap.release()
        return shifts
    h, w = prev.shape[:2]
    prev_g = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    cum_dx, cum_dy, cum_s = 0.0, 0.0, 1.0

    while True:
        ok, cur = cap.read()
        if not ok:
            break
        cur_g = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)
        mask = np.zeros_like(prev_g)
        mask[int(h * 0.40):, :] = 255
        p0 = cv2.goodFeaturesToTrack(prev_g, maxCorners=160, qualityLevel=0.01, minDistance=8, mask=mask)
        if p0 is not None and len(p0) >= 8:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_g, cur_g, p0, None)
            g0, g1 = p0[st == 1], p1[st == 1]
            if len(g0) >= 6:
                M, _ = cv2.estimateAffinePartial2D(g0, g1, method=cv2.RANSAC, ransacReprojThreshold=3.0)
                if M is not None:
                    dx, dy = float(M[0, 2]), float(M[1, 2])
                    sc = math.sqrt(float(M[0, 0]) ** 2 + float(M[1, 0]) ** 2)
                    cum_dx += dx
                    cum_dy += dy
                    cum_s = max(0.75, min(1.45, cum_s * sc))
        shifts.append((cum_dx, cum_dy, cum_s))
        prev_g = cur_g
    cap.release()
    return shifts


def build_person_seg_fn():
    """Return optional per-frame person alpha segmenter (MediaPipe if installed, else None)."""
    try:
        import mediapipe as mp
        seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
        def _alpha(bgr: np.ndarray) -> np.ndarray:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            res = seg.process(rgb)
            if res.segmentation_mask is None:
                return np.zeros(bgr.shape[:2], dtype=np.float32)
            m = cv2.GaussianBlur(res.segmentation_mask.astype(np.float32), (7, 7), 0)
            return np.clip((m - 0.45) / 0.25, 0.0, 1.0)
        return _alpha
    except Exception:
        return None


def draw_dust_puff(frame: np.ndarray, cx: int, cy: int, u: float, w: int):
    if not (0.0 <= u <= 0.45):
        return
    p = u / 0.45
    alpha = (1.0 - p) * 0.38
    overlay = frame.copy()
    rng = np.random.default_rng(303)
    for _ in range(14):
        ang = rng.uniform(-math.pi, 0.15)
        dist = p * w * rng.uniform(0.06, 0.22)
        rx = int(cx + math.cos(ang) * dist)
        ry = int(cy + math.sin(ang) * dist * 0.28)
        rad = max(6, int((1.0 - p * 0.5) * w * rng.uniform(0.015, 0.038)))
        cv2.circle(overlay, (rx, ry), rad, (225, 228, 232), -1, lineType=cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)


def composite_3d_video(video_path: Path, combo: str, words: list[str], out_dir: Path, stills_only: bool):
    out_dir.mkdir(parents=True, exist_ok=True)
    shifts = solve_camera_shifts(video_path)
    seg_fn = build_person_seg_fn()

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dur = total / fps

    sprites = [render_brushed_silver_word(wd, w, int(h * 0.34), depth_px=max(14, w // 54)) for wd in words]
    seg_dur = dur / max(1, len(words))

    tmp = Path(tempfile.mkdtemp(prefix="tracked3d_"))
    silent_mp4 = tmp / "tracked_silent.mp4"
    writer = None if stills_only else cv2.VideoWriter(str(silent_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    still_indices = {min(total - 1, int((i + 0.45) * seg_dur * fps)) for i in range(len(words))}

    f_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if stills_only and f_idx not in still_indices:
                f_idx += 1
                continue

            t = f_idx / fps
            w_i = min(len(words) - 1, int(t / seg_dur))
            u = (t - w_i * seg_dur) / max(0.001, seg_dur)
            bgra, sh_alpha = sprites[w_i]
            sh_h, sh_w = bgra.shape[:2]

            # Reference camera anchor at word entry frame so word stays locked to world surface!
            entry_f = min(len(shifts) - 1, int(w_i * seg_dur * fps))
            cur_f = min(len(shifts) - 1, f_idx)
            dx = shifts[cur_f][0] - shifts[entry_f][0]
            dy = shifts[cur_f][1] - shifts[entry_f][1]

            # Behavior choreography per combo
            beh = ["fall", "rise", "slide"][w_i % 3] if combo == "fall-rise-slide" else combo
            anim_dx = anim_dy = 0.0
            base_y = int(h * 0.62)
            if beh == "fall" or (combo == "fall-wall-slide" and w_i == 0):
                drop = max(0.0, 1.0 - min(1.0, u / 0.18) ** 2.2)
                anim_dy = -drop * h * 0.55
            elif beh == "rise":
                rise = max(0.0, 1.0 - min(1.0, u / 0.24) ** 0.6)
                anim_dy = rise * h * 0.22
            elif beh == "slide" or combo == "edge-rail-path":
                anim_dx = (0.5 - min(1.0, u / 0.35)) * w * 0.32
            elif combo == "fall-wall-slide" and w_i == 1:
                base_y = int(h * 0.36)
            elif combo == "behind-the-head":
                base_y = int(h * 0.24)
                dx *= 0.35
                dy *= 0.35

            person_orig = frame.copy() if seg_fn is not None else None
            p_alpha = seg_fn(person_orig) if person_orig is not None else None

            M = np.float32([[1, 0, dx + anim_dx], [0, 1, base_y - sh_h // 2 + dy + anim_dy]])
            warped_word = cv2.warpAffine(bgra, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
            warped_sh = cv2.warpAffine(sh_alpha, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

            # Ground shadow composite
            frame = (frame.astype(np.float32) * (1.0 - warped_sh[..., None] * 0.55)).astype(np.uint8)
            if beh == "fall" and u >= 0.17:
                draw_dust_puff(frame, int(w * 0.5 + dx), int(base_y + sh_h * 0.22 + dy), u - 0.17, w)

            # 3D brushed-silver word composite
            wa = (warped_word[..., 3:4].astype(np.float32)) / 255.0
            frame = np.clip(frame.astype(np.float32) * (1.0 - wa) + warped_word[..., :3].astype(np.float32) * wa, 0, 255).astype(np.uint8)

            # Foreground person occlusion composite (person walks IN FRONT of 3D word)
            if p_alpha is not None:
                pa = p_alpha[..., None]
                frame = np.clip(frame.astype(np.float32) * (1.0 - pa) + person_orig.astype(np.float32) * pa, 0, 255).astype(np.uint8)

            if f_idx in still_indices:
                sp = out_dir / f"still_word_{w_i+1:02d}_{words[w_i]}.png"
                cv2.imwrite(str(sp), frame)
                print(f"Saved tracked preview still -> {sp}")

            if writer is not None:
                writer.write(frame)
            f_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if not stills_only:
        final_mp4 = out_dir / "tracked_3d_final.mp4"
        subprocess.run([
            "ffmpeg", "-y", "-i", str(silent_mp4), "-i", str(video_path),
            "-map", "0:v:0", "-map", "1:a?",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-shortest", str(final_mp4)
        ], check=True)
        print(f"Rendered Tracked 3D Words MP4 -> {final_mp4}")
    shutil.rmtree(tmp, ignore_errors=True)


def main():
    p = argparse.ArgumentParser(description="Render camera-tracked brushed-silver 3D words onto moving footage.")
    p.add_argument("video", help="Path to raw.mp4")
    p.add_argument("--combo", choices=["fall-rise-slide", "edge-rail-path", "fall-wall-slide", "behind-the-head"], default="fall-rise-slide")
    p.add_argument("--words", default="LUXURY,LIVING,SOLD", help="Comma-separated 3D words")
    p.add_argument("--out", default="./tracked-out")
    p.add_argument("--stills-only", action="store_true")
    args = p.parse_args()
    words = [w.strip().upper() for w in args.words.split(",") if w.strip()]
    composite_3d_video(Path(args.video).resolve(), args.combo, words, Path(args.out).resolve(), args.stills_only)


if __name__ == "__main__":
    main()
