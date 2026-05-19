#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LATI particle detector, marker-watershed version.

This version does not treat one connected white region as one particle.  It
first finds local brightness peaks inside the magenta ROI, then uses those peaks
as markers to split connected agglutination regions with watershed.

Examples:
    python main.py --input before.jpg --output-dir output/lati_before_ws --save-debug
    python main.py --input data/494_8948_260129.JPG --output-dir output/lati_494_ws --save-debug
    python main.py --input data --output-dir output/lati_data_ws
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy import stats
from skimage.feature import peak_local_max
from skimage.segmentation import find_boundaries, watershed


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


@dataclass(frozen=True)
class RoiInfo:
    mask: np.ndarray
    mode: str
    cx: float | None = None
    cy: float | None = None
    ax: float | None = None
    ay: float | None = None


@dataclass(frozen=True)
class Particle:
    particle_id: int
    area_px: int
    centroid_x: float
    centroid_y: float
    peak_x: int
    peak_y: int
    bbox_x0: int
    bbox_y0: int
    bbox_x1: int
    bbox_y1: int
    mean_gray: float
    max_gray: float
    peak_gray: float
    mean_score: float
    max_score: float
    peak_score: float
    integrated_score: float
    integrated_gray_excess: float


@dataclass(frozen=True)
class DetectionResult:
    image_path: Path
    roi: RoiInfo
    particles: list[Particle]
    particle_count: int
    threshold_seed: float
    threshold_mask: float
    threshold_outline: float
    gray_baseline: float
    roi_area_px: int
    candidate_area_px: int
    outline_area_px: int
    segmented_area_px: int
    integrated_score: float
    integrated_gray_excess: float
    seed_count: int
    mode: str


def odd_at_least(value: int, minimum: int = 3) -> int:
    value = max(minimum, int(round(value)))
    return value if value % 2 else value + 1


def robust_sigma(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=np.float32)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0, 0.0, 0.0
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    return median, mad, 1.4826 * mad


def parse_concentration(path: Path) -> float | None:
    match = re.match(r"^(\d{3})_", path.stem)
    if not match:
        return None
    return int(match.group(1)) / 100.0


def iter_image_paths(input_path: Path) -> list[Path]:
    if input_path.is_dir():
        return sorted(
            p for p in input_path.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
    if any(ch in str(input_path) for ch in "*?[]"):
        return sorted(
            p for p in input_path.parent.glob(input_path.name)
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
    return [input_path]


def magenta_mask(rgb_small: np.ndarray) -> np.ndarray:
    arr = rgb_small.astype(np.int16)
    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]
    score = r + b - 2 * g
    mask = (
        (r > 85)
        & (b > 45)
        & (score > 95)
        & (r > g * 1.45)
        & (b > g * 1.15)
    )
    mask = ndi.binary_opening(mask, structure=np.ones((3, 3), dtype=bool))
    mask = ndi.binary_closing(mask, structure=np.ones((9, 9), dtype=bool))
    return mask


def largest_component(mask: np.ndarray, min_area: int) -> np.ndarray | None:
    labels, n_labels = ndi.label(mask)
    if n_labels == 0:
        return None
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    label_id = int(np.argmax(counts))
    if counts[label_id] < min_area:
        return None
    return labels == label_id


def runs_from_bool(vec: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    vec = np.asarray(vec, dtype=bool)
    if vec.size == 0:
        return []
    padded = np.pad(vec.astype(np.int8), (1, 1), constant_values=0)
    changes = np.flatnonzero(np.diff(padded))
    runs = [(int(changes[i]), int(changes[i + 1])) for i in range(0, len(changes), 2)]
    return [(a, b) for a, b in runs if (b - a) >= min_len]


def ellipse_mask(shape: tuple[int, int], cx: float, cy: float, ax: float, ay: float) -> np.ndarray:
    h, w = shape
    y, x = np.ogrid[:h, :w]
    return (((x - cx) / ax) ** 2 + ((y - cy) / ay) ** 2) <= 1.0


def auto_roi_from_magenta(rgb: np.ndarray, shrink_px: int | None = None) -> RoiInfo | None:
    h, w = rgb.shape[:2]
    long_edge = max(h, w)
    scale = min(1.0, 1200.0 / long_edge)
    if scale < 1.0:
        small_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        rgb_small = np.asarray(Image.fromarray(rgb).resize(small_size, Image.Resampling.BILINEAR))
    else:
        rgb_small = rgb

    mh, mw = rgb_small.shape[:2]
    mag = magenta_mask(rgb_small)
    comp = largest_component(mag, min_area=max(200, int(0.003 * mh * mw)))
    if comp is None:
        return None

    ys, xs = np.nonzero(comp)
    cx0 = int(np.median(xs))
    cy0 = int(np.median(ys))
    band_y = max(2, int(round(mh * 0.012)))
    band_x = max(2, int(round(mw * 0.012)))

    row = comp[max(0, cy0 - band_y):min(mh, cy0 + band_y + 1), :].any(axis=0)
    col = comp[:, max(0, cx0 - band_x):min(mw, cx0 + band_x + 1)].any(axis=1)
    row_runs = runs_from_bool(row, min_len=max(6, int(mw * 0.025)))
    col_runs = runs_from_bool(col, min_len=max(6, int(mh * 0.025)))

    if len(row_runs) >= 2:
        left_inner = row_runs[0][1]
        right_inner = row_runs[-1][0]
        cx = (left_inner + right_inner) / 2.0
        ax = (right_inner - left_inner) / 2.0
    else:
        x0, x1 = int(xs.min()), int(xs.max())
        cx = (x0 + x1) / 2.0
        ax = (x1 - x0) * 0.37

    if len(col_runs) >= 2:
        top_inner = col_runs[0][1]
        bottom_inner = col_runs[-1][0]
        cy = (top_inner + bottom_inner) / 2.0
        ay = (bottom_inner - top_inner) / 2.0
    else:
        y0, y1 = int(ys.min()), int(ys.max())
        cy = (y0 + y1) / 2.0
        ay = (y1 - y0) * 0.33

    inv_scale = 1.0 / scale
    cx *= inv_scale
    cy *= inv_scale
    ax *= inv_scale
    ay *= inv_scale

    if shrink_px is None:
        shrink_px = max(3, int(round(min(h, w) * 0.006)))
    ax = max(2.0, ax - shrink_px)
    ay = max(2.0, ay - shrink_px)

    roi = ellipse_mask((h, w), cx, cy, ax, ay)
    if int(roi.sum()) < max(100, int(0.01 * h * w)):
        return None
    return RoiInfo(mask=roi, mode="magenta", cx=cx, cy=cy, ax=ax, ay=ay)


def fallback_roi(rgb: np.ndarray, mode: str) -> RoiInfo:
    h, w = rgb.shape[:2]
    if mode == "ellipse":
        margin = max(1, int(round(min(h, w) * 0.015)))
        cx = (w - 1) / 2.0
        cy = (h - 1) / 2.0
        ax = max(2.0, w / 2.0 - margin)
        ay = max(2.0, h / 2.0 - margin)
        return RoiInfo(
            mask=ellipse_mask((h, w), cx, cy, ax, ay),
            mode="fallback_ellipse",
            cx=cx,
            cy=cy,
            ax=ax,
            ay=ay,
        )
    return RoiInfo(mask=np.ones((h, w), dtype=bool), mode="fallback_full")


def make_roi(rgb: np.ndarray, mode: str, shrink_px: int | None) -> RoiInfo:
    if mode == "full":
        return fallback_roi(rgb, "full")
    if mode == "ellipse":
        return fallback_roi(rgb, "ellipse")
    detected = auto_roi_from_magenta(rgb, shrink_px=shrink_px)
    if detected is not None:
        return detected
    return fallback_roi(rgb, "full")


def local_particle_score(gray: np.ndarray, bg_sigma: float, tophat_size: int) -> np.ndarray:
    gray = gray.astype(np.float32)
    background = ndi.gaussian_filter(gray, sigma=bg_sigma)
    high_pass = np.maximum(gray - background, 0.0)
    opened = ndi.grey_opening(gray, size=(tophat_size, tophat_size))
    white_tophat = np.maximum(gray - opened, 0.0)
    return np.maximum(high_pass, white_tophat).astype(np.float32, copy=False)


def padded_bbox(mask: np.ndarray, pad: int) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return 0, mask.shape[0], 0, mask.shape[1]
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(mask.shape[0], int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(mask.shape[1], int(xs.max()) + pad + 1)
    return y0, y1, x0, x1


def build_candidate_mask(
    gray: np.ndarray,
    score: np.ndarray,
    roi_mask: np.ndarray,
    threshold_mask: float,
    gray_baseline: float,
    gray_offset: float,
) -> np.ndarray:
    candidate = (score >= threshold_mask) & (gray >= gray_baseline + gray_offset) & roi_mask
    candidate = ndi.binary_opening(candidate, structure=np.ones((2, 2), dtype=bool))
    candidate = ndi.binary_closing(candidate, structure=np.ones((2, 2), dtype=bool))
    return candidate


def find_particle_seeds(
    peak_image: np.ndarray,
    roi_mask: np.ndarray,
    threshold_seed: float,
    min_distance: int,
    max_peaks: int | None,
) -> np.ndarray:
    coords = peak_local_max(
        peak_image,
        min_distance=max(1, int(min_distance)),
        threshold_abs=float(threshold_seed),
        labels=roi_mask.astype(np.uint8),
        exclude_border=False,
        num_peaks=max_peaks if max_peaks and max_peaks > 0 else np.inf,
    )
    return coords.astype(np.int32, copy=False)


def markers_from_coords(shape: tuple[int, int], coords_yx: np.ndarray) -> np.ndarray:
    markers = np.zeros(shape, dtype=np.int32)
    if coords_yx.size == 0:
        return markers
    labels = np.arange(1, coords_yx.shape[0] + 1, dtype=np.int32)
    markers[coords_yx[:, 0], coords_yx[:, 1]] = labels
    return markers


def cleanup_segments(labels: np.ndarray, min_area: int, max_area: int | None) -> np.ndarray:
    if labels.max() == 0:
        return labels.astype(np.int32, copy=False)
    counts = np.bincount(labels.ravel())
    keep = counts >= int(min_area)
    keep[0] = False
    if max_area is not None and max_area > 0:
        keep &= counts <= int(max_area)
    cleaned = np.zeros(labels.shape, dtype=np.int32)
    source_labels = np.flatnonzero(keep)
    for new_label, source_label in enumerate(source_labels, start=1):
        cleaned[labels == source_label] = new_label
    return cleaned


def outline_labels_from_segments(
    labels: np.ndarray,
    gray: np.ndarray,
    score: np.ndarray,
    threshold_outline: float,
    gray_baseline: float,
    gray_offset: float,
) -> np.ndarray:
    core_mask = (labels > 0) & (score >= threshold_outline) & (gray >= gray_baseline + gray_offset)
    return (labels * core_mask).astype(np.int32, copy=False)


def collect_particles(
    labels: np.ndarray,
    gray: np.ndarray,
    score: np.ndarray,
    peak_image: np.ndarray,
    gray_baseline: float,
    x_offset: int = 0,
    y_offset: int = 0,
) -> list[Particle]:
    particles: list[Particle] = []
    objects = ndi.find_objects(labels)
    for label_id, slc in enumerate(objects, start=1):
        if slc is None:
            continue
        region = labels[slc] == label_id
        area = int(region.sum())
        if area == 0:
            continue

        local_peak = peak_image[slc].copy()
        local_peak[~region] = -np.inf
        peak_flat = int(np.argmax(local_peak))
        peak_local_y, peak_local_x = np.unravel_index(peak_flat, region.shape)
        peak_y_local = int(peak_local_y + slc[0].start)
        peak_x_local = int(peak_local_x + slc[1].start)
        peak_y = peak_y_local + y_offset
        peak_x = peak_x_local + x_offset

        ys, xs = np.nonzero(region)
        yy = ys + slc[0].start
        xx = xs + slc[1].start
        g_vals = gray[yy, xx]
        s_vals = score[yy, xx]
        integrated_score = float(s_vals.sum())
        integrated_gray_excess = float(np.maximum(g_vals - gray_baseline, 0).sum())

        particles.append(
            Particle(
                particle_id=label_id,
                area_px=area,
                centroid_x=float(xx.mean() + x_offset),
                centroid_y=float(yy.mean() + y_offset),
                peak_x=peak_x,
                peak_y=peak_y,
                bbox_x0=int(xx.min() + x_offset),
                bbox_y0=int(yy.min() + y_offset),
                bbox_x1=int(xx.max() + 1 + x_offset),
                bbox_y1=int(yy.max() + 1 + y_offset),
                mean_gray=float(g_vals.mean()),
                max_gray=float(g_vals.max()),
                peak_gray=float(gray[peak_y_local, peak_x_local]),
                mean_score=float(s_vals.mean()),
                max_score=float(s_vals.max()),
                peak_score=float(score[peak_y_local, peak_x_local]),
                integrated_score=integrated_score,
                integrated_gray_excess=integrated_gray_excess,
            )
        )
    return particles


def detect_particles(image_path: Path, args: argparse.Namespace) -> tuple[DetectionResult, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rgb = np.asarray(Image.open(image_path).convert("RGB"))
    h, w = rgb.shape[:2]
    short = min(h, w)

    bg_sigma = args.bg_sigma
    if bg_sigma is None:
        bg_sigma = float(max(3.0, min(45.0, short / 120.0)))

    tophat_size = args.tophat_size
    if tophat_size is None:
        tophat_size = odd_at_least(max(7, min(41, int(round(short / 110.0)))), 7)
    else:
        tophat_size = odd_at_least(tophat_size, 3)

    min_distance = args.peak_min_distance
    if min_distance is None:
        min_distance = max(2, int(round(short / 900.0)))

    min_area = args.min_area
    if min_area is None:
        min_area = 1 if short < 500 else 3

    roi = make_roi(rgb, args.roi, shrink_px=args.roi_shrink_px)
    gray_full = np.asarray(Image.fromarray(rgb).convert("L"), dtype=np.float32)

    pad = int(max(32, math.ceil(3.0 * bg_sigma), 2 * tophat_size))
    y0, y1, x0, x1 = padded_bbox(roi.mask, pad=pad)
    gray = gray_full[y0:y1, x0:x1]
    roi_mask = roi.mask[y0:y1, x0:x1]

    score = local_particle_score(gray, bg_sigma=bg_sigma, tophat_size=tophat_size)

    roi_scores = score[roi_mask]
    median_score, _mad_score, sigma_score = robust_sigma(roi_scores)
    threshold_seed = max(args.min_seed_score, median_score + args.seed_sigma * sigma_score)
    threshold_mask = max(args.min_mask_score, median_score + args.mask_sigma * sigma_score)
    threshold_outline = max(args.min_outline_score, median_score + args.outline_sigma * sigma_score)

    gray_roi = gray[roi_mask]
    gray_baseline = float(np.median(gray_roi)) if gray_roi.size else 0.0

    candidate = build_candidate_mask(
        gray=gray,
        score=score,
        roi_mask=roi_mask,
        threshold_mask=threshold_mask,
        gray_baseline=gray_baseline,
        gray_offset=args.gray_offset,
    )

    peak_image = ndi.gaussian_filter(score, sigma=float(args.peak_smooth_sigma)).astype(np.float32, copy=False)
    coords = find_particle_seeds(
        peak_image=peak_image,
        roi_mask=candidate,
        threshold_seed=threshold_seed,
        min_distance=min_distance,
        max_peaks=args.max_peaks,
    )
    if args.summary_only:
        labels = np.zeros(gray.shape, dtype=np.int32)
        outline_labels = np.zeros(gray.shape, dtype=np.int32)
        particles: list[Particle] = []
        segmented_mask = (score >= threshold_outline) & (gray >= gray_baseline + args.gray_offset) & roi_mask
        outline_mask = segmented_mask
        particle_count = int(coords.shape[0])
        mode = "peak_summary"
    else:
        markers = markers_from_coords(gray.shape, coords)
        if coords.size == 0:
            labels = np.zeros(gray.shape, dtype=np.int32)
        else:
            labels = watershed(
                -peak_image,
                markers=markers,
                mask=candidate,
                compactness=float(args.watershed_compactness),
            ).astype(np.int32, copy=False)

        labels = cleanup_segments(labels, min_area=int(min_area), max_area=args.max_segment_area)
        outline_labels = outline_labels_from_segments(
            labels=labels,
            gray=gray,
            score=score,
            threshold_outline=threshold_outline,
            gray_baseline=gray_baseline,
            gray_offset=args.gray_offset,
        )
        particles = collect_particles(labels, gray, score, peak_image, gray_baseline, x_offset=x0, y_offset=y0)
        segmented_mask = labels > 0
        outline_mask = outline_labels > 0
        particle_count = len(particles)
        mode = "watershed"

    score_full = np.zeros(gray_full.shape, dtype=np.float32)
    score_full[y0:y1, x0:x1] = score
    candidate_full = np.zeros(gray_full.shape, dtype=bool)
    candidate_full[y0:y1, x0:x1] = candidate
    labels_full = np.zeros(gray_full.shape, dtype=np.int32)
    labels_full[y0:y1, x0:x1] = labels
    outline_labels_full = np.zeros(gray_full.shape, dtype=np.int32)
    outline_labels_full[y0:y1, x0:x1] = outline_labels

    result = DetectionResult(
        image_path=image_path,
        roi=roi,
        particles=particles,
        particle_count=particle_count,
        threshold_seed=float(threshold_seed),
        threshold_mask=float(threshold_mask),
        threshold_outline=float(threshold_outline),
        gray_baseline=gray_baseline,
        roi_area_px=int(roi.mask.sum()),
        candidate_area_px=int(candidate.sum()),
        outline_area_px=int(outline_mask.sum()),
        segmented_area_px=int(segmented_mask.sum()),
        integrated_score=float(score[segmented_mask].sum()) if segmented_mask.any() else 0.0,
        integrated_gray_excess=float(np.maximum(gray[segmented_mask] - gray_baseline, 0).sum()) if segmented_mask.any() else 0.0,
        seed_count=int(coords.shape[0]),
        mode=mode,
    )
    return result, rgb, score_full, candidate_full, labels_full, outline_labels_full


def binary_edge(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return np.zeros(mask.shape, dtype=bool)
    eroded = ndi.binary_erosion(mask, structure=np.ones((3, 3), dtype=bool))
    return mask & ~eroded


def save_overlay(output_path: Path, rgb: np.ndarray, roi: RoiInfo, labels: np.ndarray, particles: list[Particle]) -> None:
    overlay = rgb.copy()
    boundaries = find_boundaries(labels, connectivity=1, mode="inner") if labels.max() > 0 else np.zeros(labels.shape, dtype=bool)
    roi_edge = binary_edge(roi.mask) if roi.mode != "fallback_full" else np.zeros_like(roi.mask)

    overlay[boundaries] = np.array([255, 230, 0], dtype=np.uint8)
    overlay[roi_edge] = np.array([0, 210, 255], dtype=np.uint8)

    image = Image.fromarray(overlay)
    draw = ImageDraw.Draw(image)
    radius = max(1, min(2, int(round(min(rgb.shape[:2]) / 1800.0))))
    for particle in particles:
        x = particle.peak_x
        y = particle.peak_y
        draw.line((x - radius, y, x + radius, y), fill=(0, 255, 255), width=1)
        draw.line((x, y - radius, x, y + radius), fill=(0, 255, 255), width=1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, quality=95)


def save_score_image(output_path: Path, score: np.ndarray, roi_mask: np.ndarray) -> None:
    vals = score[roi_mask]
    hi = float(np.percentile(vals, 99.5)) if vals.size else 1.0
    hi = max(hi, 1.0)
    scaled = np.clip(score / hi * 255.0, 0, 255).astype(np.uint8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(scaled).save(output_path)


def save_mask(output_path: Path, mask: np.ndarray) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask.astype(np.uint8) * 255)).save(output_path)


def save_label_boundaries(output_path: Path, labels: np.ndarray) -> None:
    boundaries = find_boundaries(labels, connectivity=1, mode="inner") if labels.max() > 0 else np.zeros(labels.shape, dtype=bool)
    save_mask(output_path, boundaries)


def write_particle_csv(path: Path, result: DetectionResult) -> None:
    fieldnames = [
        "image_name",
        "particle_id",
        "area_px",
        "centroid_x",
        "centroid_y",
        "peak_x",
        "peak_y",
        "bbox_x0",
        "bbox_y0",
        "bbox_x1",
        "bbox_y1",
        "mean_gray",
        "max_gray",
        "peak_gray",
        "mean_score",
        "max_score",
        "peak_score",
        "integrated_score",
        "integrated_gray_excess",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for p in result.particles:
            writer.writerow(
                {
                    "image_name": result.image_path.name,
                    "particle_id": p.particle_id,
                    "area_px": p.area_px,
                    "centroid_x": f"{p.centroid_x:.3f}",
                    "centroid_y": f"{p.centroid_y:.3f}",
                    "peak_x": p.peak_x,
                    "peak_y": p.peak_y,
                    "bbox_x0": p.bbox_x0,
                    "bbox_y0": p.bbox_y0,
                    "bbox_x1": p.bbox_x1,
                    "bbox_y1": p.bbox_y1,
                    "mean_gray": f"{p.mean_gray:.3f}",
                    "max_gray": f"{p.max_gray:.3f}",
                    "peak_gray": f"{p.peak_gray:.3f}",
                    "mean_score": f"{p.mean_score:.3f}",
                    "max_score": f"{p.max_score:.3f}",
                    "peak_score": f"{p.peak_score:.3f}",
                    "integrated_score": f"{p.integrated_score:.3f}",
                    "integrated_gray_excess": f"{p.integrated_gray_excess:.3f}",
                }
            )


def summary_row(result: DetectionResult) -> dict[str, object]:
    particles = result.particles
    particle_count = result.particle_count
    roi_area = max(1, result.roi_area_px)
    mean_area = float(np.mean([p.area_px for p in particles])) if particles else 0.0
    median_area = float(np.median([p.area_px for p in particles])) if particles else 0.0
    mean_gray = float(np.mean([p.mean_gray for p in particles])) if particles else 0.0
    concentration = parse_concentration(result.image_path)
    return {
        "image_name": result.image_path.name,
        "concentration": "" if concentration is None else f"{concentration:.3f}",
        "mode": result.mode,
        "roi_mode": result.roi.mode,
        "roi_area_px": result.roi_area_px,
        "threshold_seed": f"{result.threshold_seed:.3f}",
        "threshold_mask": f"{result.threshold_mask:.3f}",
        "threshold_outline": f"{result.threshold_outline:.3f}",
        "gray_baseline": f"{result.gray_baseline:.3f}",
        "seed_count": result.seed_count,
        "particle_count": particle_count,
        "candidate_area_px": result.candidate_area_px,
        "outline_area_px": result.outline_area_px,
        "segmented_area_px": result.segmented_area_px,
        "outline_area_density": f"{result.outline_area_px / roi_area:.8f}",
        "segmented_area_density": f"{result.segmented_area_px / roi_area:.8f}",
        "particle_count_density": f"{particle_count / roi_area:.8f}",
        "mean_particle_area_px": f"{mean_area:.3f}",
        "median_particle_area_px": f"{median_area:.3f}",
        "mean_particle_gray": f"{mean_gray:.3f}",
        "integrated_score": f"{result.integrated_score:.3f}",
        "integrated_gray_excess": f"{result.integrated_gray_excess:.3f}",
        "integrated_score_density": f"{result.integrated_score / roi_area:.8f}",
        "integrated_gray_excess_density": f"{result.integrated_gray_excess / roi_area:.8f}",
        "roi_cx": "" if result.roi.cx is None else f"{result.roi.cx:.3f}",
        "roi_cy": "" if result.roi.cy is None else f"{result.roi.cy:.3f}",
        "roi_ax": "" if result.roi.ax is None else f"{result.roi.ax:.3f}",
        "roi_ay": "" if result.roi.ay is None else f"{result.roi.ay:.3f}",
    }


def write_rows_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def to_float(value: object) -> float | None:
    try:
        if value == "":
            return None
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def write_dose_response_csv(output_dir: Path, rows: list[dict[str, object]]) -> None:
    metrics = [
        "particle_count",
        "outline_area_density",
        "segmented_area_density",
        "particle_count_density",
        "integrated_score_density",
        "integrated_gray_excess_density",
    ]
    grouped: dict[float, list[dict[str, object]]] = {}
    for row in rows:
        conc = to_float(row.get("concentration"))
        if conc is None:
            continue
        grouped.setdefault(conc, []).append(row)
    if not grouped:
        return

    out_rows: list[dict[str, object]] = []
    for conc in sorted(grouped):
        group = grouped[conc]
        out: dict[str, object] = {"concentration": f"{conc:.3f}", "n_images": len(group)}
        for metric in metrics:
            values = np.asarray([to_float(r.get(metric)) for r in group if to_float(r.get(metric)) is not None], dtype=np.float64)
            if values.size == 0:
                out[f"{metric}_mean"] = ""
                out[f"{metric}_sd"] = ""
                continue
            out[f"{metric}_mean"] = f"{float(values.mean()):.8f}"
            out[f"{metric}_sd"] = f"{float(values.std(ddof=1)):.8f}" if values.size > 1 else "0.00000000"
        out_rows.append(out)
    write_rows_csv(output_dir / "dose_response.csv", out_rows)


def write_correlation_csv(output_dir: Path, rows: list[dict[str, object]]) -> None:
    metrics = [
        "particle_count",
        "outline_area_density",
        "segmented_area_density",
        "particle_count_density",
        "integrated_score_density",
        "integrated_gray_excess_density",
    ]
    out_rows: list[dict[str, object]] = []
    for metric in metrics:
        xs: list[float] = []
        ys: list[float] = []
        for row in rows:
            conc = to_float(row.get("concentration"))
            value = to_float(row.get(metric))
            if conc is None or value is None:
                continue
            xs.append(conc)
            ys.append(value)
        if len(xs) < 3 or len(set(ys)) < 2:
            continue
        x = np.asarray(xs, dtype=np.float64)
        y = np.asarray(ys, dtype=np.float64)
        pearson = float(np.corrcoef(x, y)[0, 1])
        spearman = float(stats.spearmanr(x, y).statistic)
        out_rows.append(
            {
                "metric": metric,
                "n_images": len(xs),
                "pearson_r": f"{pearson:.6f}",
                "spearman_r": f"{spearman:.6f}",
            }
        )
    if out_rows:
        write_rows_csv(output_dir / "correlation.csv", out_rows)


def process_images(args: argparse.Namespace) -> list[dict[str, object]]:
    input_paths = iter_image_paths(Path(args.input))
    if not input_paths:
        raise FileNotFoundError(f"No images found: {args.input}")

    output_dir = Path(args.output_dir)
    summary_rows: list[dict[str, object]] = []
    for image_path in input_paths:
        if not image_path.exists():
            raise FileNotFoundError(image_path)

        result, rgb, score, candidate, labels, outline_labels = detect_particles(image_path, args)
        stem = image_path.stem

        if not args.no_overlay:
            overlay_labels = labels if args.overlay_outline == "watershed" else outline_labels
            save_overlay(output_dir / f"{stem}_overlay.jpg", rgb, result.roi, overlay_labels, result.particles)
        if args.save_debug:
            save_score_image(output_dir / f"{stem}_score.png", score, result.roi.mask)
            save_mask(output_dir / f"{stem}_candidate_mask.png", candidate)
            save_mask(output_dir / f"{stem}_outline_mask.png", outline_labels > 0)
            save_mask(output_dir / f"{stem}_segmented_mask.png", labels > 0)
            save_label_boundaries(output_dir / f"{stem}_watershed_boundaries.png", labels)
            save_label_boundaries(output_dir / f"{stem}_outline_boundaries.png", outline_labels)

        if not args.summary_only:
            write_particle_csv(output_dir / f"{stem}_particles.csv", result)

        row = summary_row(result)
        summary_rows.append(row)
        print(
            f"{image_path.name}: seeds={row['seed_count']} particles={row['particle_count']} "
            f"outline_area={row['outline_area_px']} area={row['segmented_area_px']} roi={row['roi_mode']} "
            f"seed_thr={row['threshold_seed']} mask_thr={row['threshold_mask']} outline_thr={row['threshold_outline']}"
        )

    write_rows_csv(output_dir / "summary.csv", summary_rows)
    write_dose_response_csv(output_dir, summary_rows)
    write_correlation_csv(output_dir, summary_rows)
    return summary_rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Detect LATI particles with peak markers and watershed separation.")
    parser.add_argument("--input", default="before.jpg", help="Image, folder, or glob. Default: before.jpg")
    parser.add_argument("--output-dir", default="output/lati_ws", help="Output directory.")
    parser.add_argument("--roi", choices=["auto", "full", "ellipse"], default="auto", help="ROI mode. auto detects the magenta frame.")
    parser.add_argument("--roi-shrink-px", type=int, default=None, help="Shrink auto magenta ROI inward by this many pixels.")

    parser.add_argument("--bg-sigma", type=float, default=None, help="Gaussian background sigma. Auto if omitted.")
    parser.add_argument("--tophat-size", type=int, default=None, help="White top-hat size. Auto if omitted.")
    parser.add_argument("--gray-offset", type=float, default=4.0, help="Gray-level floor above ROI median.")

    parser.add_argument("--seed-sigma", type=float, default=2.2, help="Robust sigma multiplier for seed peaks.")
    parser.add_argument("--mask-sigma", type=float, default=0.85, help="Robust sigma multiplier for watershed mask.")
    parser.add_argument("--outline-sigma", type=float, default=1.6, help="Robust sigma multiplier for the visible yellow outline.")
    parser.add_argument("--min-seed-score", type=float, default=10.0, help="Minimum local contrast for seed peaks.")
    parser.add_argument("--min-mask-score", type=float, default=6.0, help="Minimum local contrast for watershed mask.")
    parser.add_argument("--min-outline-score", type=float, default=10.0, help="Minimum local contrast for the visible yellow outline.")
    parser.add_argument("--peak-smooth-sigma", type=float, default=0.8, help="Smoothing before local maxima detection.")
    parser.add_argument("--peak-min-distance", type=int, default=None, help="Minimum seed distance in pixels. Auto if omitted.")
    parser.add_argument("--max-peaks", type=int, default=None, help="Optional cap on seed count.")

    parser.add_argument("--min-area", type=int, default=None, help="Minimum watershed segment area. Auto by image size if omitted.")
    parser.add_argument("--max-segment-area", type=int, default=None, help="Optional maximum watershed segment area.")
    parser.add_argument("--watershed-compactness", type=float, default=0.0, help="Watershed compactness; 0 follows intensity valleys.")
    parser.add_argument("--overlay-outline", choices=["core", "watershed"], default="core", help="core draws a tighter particle edge; watershed draws the full catchment.")
    parser.add_argument("--summary-only", action="store_true", help="Skip watershed and particle CSV; use peak count plus core area/brightness for fast dose-response analysis.")

    parser.add_argument("--save-debug", action="store_true", help="Save score/mask/boundary images.")
    parser.add_argument("--no-overlay", action="store_true", help="Do not save overlay images.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    process_images(args)


if __name__ == "__main__":
    main()
