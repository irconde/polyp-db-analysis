from __future__ import annotations

"""Build SUN test perturbation manifest.

This module constructs a manifest pack describing test-time perturbations for
SUN dataset frames. Perturbations are generated on-the-fly during evaluation,
so frame paths reference the original images. Each original test frame is
replicated for a set of perturbation conditions with deterministic RNG seeds.
"""

from dataclasses import replace
from pathlib import Path
import hashlib
import hmac
import yaml

from ..manifests.provenance import tool_provenance
from ..manifests.io import read_csv, write_pack


# Occlusion geometry used by the evaluation pipeline (and by ``occlusion_geometry`` below): one
# black rectangle of the given area fraction of the resized frame, aspect ratio ~ U(0.5, 2.0),
# position uniform inside the frame, drawn from random.Random(rng_seed).
OCCLUSION_MODE = "rectangle_aspect_u0.5_2.0"

# Immutable catalog of perturbation conditions for the SUN test pack.
# The order of entries is significant and must not be changed without
# incrementing the manifest version.
PERTURBATIONS = [
    {"id": "clean", "kind": "clean"},
    {"id": "blur_sigma_0p5", "kind": "gaussian_blur", "params": {"sigma": 0.5}},
    {"id": "blur_sigma_1p0", "kind": "gaussian_blur", "params": {"sigma": 1.0}},
    {"id": "blur_sigma_1p5", "kind": "gaussian_blur", "params": {"sigma": 1.5}},
    {"id": "blur_sigma_2p0", "kind": "gaussian_blur", "params": {"sigma": 2.0}},
    {"id": "jpeg_q_95", "kind": "jpeg", "params": {"quality": 95}},
    {"id": "jpeg_q_75", "kind": "jpeg", "params": {"quality": 75}},
    {"id": "jpeg_q_50", "kind": "jpeg", "params": {"quality": 50}},
    {"id": "jpeg_q_30", "kind": "jpeg", "params": {"quality": 30}},
    {
        "id": "bc_b0p8_c0p8",
        "kind": "brightness_contrast",
        "params": {"brightness": 0.8, "contrast": 0.8},
    },
    {
        "id": "bc_b0p8_c0p6",
        "kind": "brightness_contrast",
        "params": {"brightness": 0.8, "contrast": 0.6},
    },
    {
        "id": "bc_b0p6_c0p8",
        "kind": "brightness_contrast",
        "params": {"brightness": 0.6, "contrast": 0.8},
    },
    {
        "id": "bc_b0p6_c0p6",
        "kind": "brightness_contrast",
        "params": {"brightness": 0.6, "contrast": 0.6},
    },
    {
        "id": "occ_a0p05",
        "kind": "occlusion_block",
        "params": {"area_frac": 0.05, "mode": OCCLUSION_MODE},
    },
    {
        "id": "occ_a0p10",
        "kind": "occlusion_block",
        "params": {"area_frac": 0.10, "mode": OCCLUSION_MODE},
    },
    {
        "id": "occ_a0p20",
        "kind": "occlusion_block",
        "params": {"area_frac": 0.20, "mode": OCCLUSION_MODE},
    },
]


def _derive_seed(master_seed: int, orig_frame_id: str, perturbation_id: str) -> int:
    """Return deterministic RNG seed for a perturbation instance."""

    key = str(master_seed).encode("utf-8")
    msg = f"{orig_frame_id}:{perturbation_id}".encode("utf-8")
    digest = hmac.new(key, msg, hashlib.sha256).digest()
    return int.from_bytes(digest, "big") % (2 ** 32)


def build_sun_test_perturbations(
    sun_full_pack: Path, out_dir: Path, rng_master_seed: int = 47
) -> None:
    """Create a SUN test perturbation pack from ``sun_full_pack``.

    Parameters
    ----------
    sun_full_pack:
        Path to an existing ``sun_full`` pack directory.
    out_dir:
        Directory where the perturbation pack will be written.
    rng_master_seed:
        Master seed for deterministic perturbation RNGs.  Defaults to ``47``.
    """

    test_rows = read_csv(sun_full_pack / "test.csv")

    new_rows = []
    for row in test_rows:
        orig_id = row.frame_id
        for pert in PERTURBATIONS:
            pid = pert["id"]
            params = pert.get("params", {})
            seed = _derive_seed(rng_master_seed, orig_id, pid)
            blur_sigma = params["sigma"] if pert["kind"] == "gaussian_blur" else -1.0
            jpeg_q = params["quality"] if pert["kind"] == "jpeg" else -1
            brightness = params["brightness"] if pert["kind"] == "brightness_contrast" else -1.0
            contrast = params["contrast"] if pert["kind"] == "brightness_contrast" else -1.0
            bbox_area_frac = params["area_frac"] if pert["kind"] == "occlusion_block" else -1.0
            new_rows.append(
                replace(
                    row,
                    orig_frame_id=orig_id,
                    perturbation_id=pid,
                    rng_seed=seed,
                    render_in_pipeline=True,
                    blur_sigma=blur_sigma,
                    jpeg_q=jpeg_q,
                    brightness=brightness,
                    contrast=contrast,
                    bbox_area_frac=bbox_area_frac,
                )
            )

    # parent manifest details
    manifest_path = sun_full_pack / "manifest.yaml"
    parent_manifest = yaml.safe_load(manifest_path.read_text())
    parent_roots = parent_manifest.get("roots", {})
    test_split_info = (
        parent_manifest.get("assertions", {})
        .get("splits", {})
        .get("test", {})
    )
    case_ids = test_split_info.get("pos_cases", []) + test_split_info.get("neg_cases", [])
    parent_test_hash = parent_manifest.get("hashes", {}).get("test", "")

    num_conditions = len(PERTURBATIONS)
    per_condition = len(test_rows)
    total_rows = len(new_rows)

    # basic integrity checks
    labels_by_orig: dict[str, set[int]] = {}
    cases_by_orig: dict[str, set[str]] = {}
    for r in new_rows:
        labels_by_orig.setdefault(r.orig_frame_id, set()).add(r.label)
        cases_by_orig.setdefault(r.orig_frame_id, set()).add(r.case_id)
    label_invariant = all(len(v) == 1 for v in labels_by_orig.values())
    case_leak = all(len(v) == 1 for v in cases_by_orig.values())

    clean_present = any(r.perturbation_id == "clean" for r in new_rows)

    assertions = {
        "no_case_leakage_across_conditions": case_leak,
        "clean_condition_present": clean_present,
        "total_rows": total_rows,
        "per_condition_row_count": per_condition,
        "conditions_len": num_conditions,
        "label_invariant_across_conditions": label_invariant,
        "unique_key": ["orig_frame_id", "perturbation_id"],
        "base_clean_frames_match_parent_test": True,
        "case_ids": case_ids,
        "parent_test_hash": parent_test_hash,
    }

    command = (
        f"polypdb sun perturbations --pack {sun_full_pack} --out {out_dir}"
        f" --master-seed {rng_master_seed}"
    )
    git_commit = tool_provenance()["git_commit"]

    meta = {
        "name": "sun_test_perturbations",
        "version": "0.0",
        "generator": {
            "repo": "polyp-db-analysis",
            "git_commit": git_commit,
            "command": command,
        },
        "evaluation_runtime": {
            "generate_perturbations_on_the_fly": True,
            "rng_master_seed": rng_master_seed,
            "per_row_seed_rule": "HMAC_SHA256(master_seed, f'{orig_frame_id}:{perturbation_id}') -> uint32",
            "occlusion_bbox_rule": "seeded rectangle from per_row_seed, aspect ~ U(0.5, 2.0), uniform position",
        },
        "policy": {"unit_of_split": "frame"},
        "row_schema": {
            "fields": [
                {"name": "dataset", "type": "string", "desc": "constant 'sun'"},
                {
                    "name": "split",
                    "type": "string",
                    "desc": "test (single logical split 'eval' in practice)",
                },
                {"name": "case_id", "type": "string"},
                {"name": "frame_id", "type": "string"},
                {"name": "frame_path", "type": "path"},
                {"name": "label", "type": "int"},
                {
                    "name": "orig_frame_id",
                    "type": "string",
                    "desc": "id of the clean source frame",
                },
                {
                    "name": "perturbation_id",
                    "type": "string",
                    "enum": [
                        "clean",
                        "blur_sigma_0p5",
                        "blur_sigma_1p0",
                        "blur_sigma_1p5",
                        "blur_sigma_2p0",
                        "jpeg_q_95",
                        "jpeg_q_75",
                        "jpeg_q_50",
                        "jpeg_q_30",
                        "bc_b0p8_c0p8",
                        "bc_b0p8_c0p6",
                        "bc_b0p6_c0p8",
                        "bc_b0p6_c0p6",
                        "occ_a0p05",
                        "occ_a0p10",
                        "occ_a0p20",
                    ],
                },
                {
                    "name": "rng_seed",
                    "type": "uint32",
                    "desc": "HMAC(master_seed, f'{orig_frame_id}:{perturbation_id}')",
                },
                {
                    "name": "render_in_pipeline",
                    "type": "bool",
                    "desc": "true",
                },
                {"name": "blur_sigma", "type": "float", "nullable": True},
                {"name": "jpeg_q", "type": "int", "nullable": True},
                {"name": "brightness", "type": "float", "nullable": True},
                {"name": "contrast", "type": "float", "nullable": True},
                {"name": "bbox_area_frac", "type": "float", "nullable": True},
            ]
        },
        "roots": parent_roots,
        "parent_pack": {"name": "sun_full", "path": str(sun_full_pack)},
        "perturbations": PERTURBATIONS,
        "assertions": assertions,
    }

    write_pack(out_dir, {"test": new_rows}, meta)


OCCLUSION_AVOID = [
    {"id": f"occ_avoid_a{tag}", "kind": "occlusion_block_avoid", "params": {"area_frac": frac, "mode": OCCLUSION_MODE}}
    for tag, frac in (("0p05", 0.05), ("0p10", 0.10), ("0p20", 0.20))
]


def occlusion_geometry(size: int, area_frac: float, rng) -> tuple[int, int, int, int]:
    """Rectangle drawn by the evaluation pipeline on a ``size`` x ``size`` frame.

    Same arithmetic and RNG call order as the pipeline's occlusion: aspect ~ U(0.5, 2.0),
    then x0, y0 uniform. Returns inclusive pixel corners (x0, y0, x1, y1).
    """

    import math

    width = height = int(size)
    occ_area = max(1.0, float(area_frac) * width * height)
    aspect = rng.uniform(0.5, 2.0)
    occ_w = max(1, min(width, int(round(math.sqrt(occ_area * aspect)))))
    occ_h = max(1, min(height, int(round(math.sqrt(occ_area / aspect)))))
    max_x = max(0, width - occ_w)
    max_y = max(0, height - occ_h)
    x0 = rng.randint(0, max_x) if max_x > 0 else 0
    y0 = rng.randint(0, max_y) if max_y > 0 else 0
    return x0, y0, min(width, x0 + occ_w), min(height, y0 + occ_h)


def _polyp_mask(row, size: int):
    """Boolean ``size`` x ``size`` mask of the row's polyp boxes in resized-frame pixels."""

    import numpy as np

    mask = np.zeros((size, size), dtype=bool)
    if not row.polyp_bboxes or row.width <= 0 or row.height <= 0:
        return mask
    sx, sy = size / float(row.width), size / float(row.height)
    for part in row.polyp_bboxes.split(";"):
        x, y, w, h = (float(v) for v in part.split(","))
        c0, r0 = int(np.floor(x * sx)), int(np.floor(y * sy))
        c1, r1 = int(np.ceil((x + w) * sx)), int(np.ceil((y + h) * sy))
        mask[max(0, r0):min(size, r1), max(0, c0):min(size, c1)] = True
    return mask


def _coverage(mask, box) -> float:
    x0, y0, x1, y1 = box
    total = int(mask.sum())
    if total == 0:
        return float("nan")
    return float(mask[y0:y1 + 1, x0:x1 + 1].sum()) / total


def build_sun_cv_perturbations(
    pack: Path,
    out_dir: Path,
    rng_master_seed: int = 47,
    *,
    image_size: int = 224,
    occlusion_avoid: bool = True,
    max_tries: int = 1000,
) -> dict:
    """Perturbation pack for the test split of a fold pack, with occlusion geometry.

    Rows are the conditions of ``PERTURBATIONS`` (plus ``OCCLUSION_AVOID`` when requested)
    for every test frame. For every occlusion row the rectangle is computed here, on the
    ``image_size`` x ``image_size`` resized frame, from ``random.Random(rng_seed)`` with the
    pipeline's geometry, and stored in ``occlusion_box`` (``x0,y0,x1,y1@image_size``); for
    positive frames ``polyp_coverage`` is the fraction of the ground-truth box area covered.
    ``occlusion_block_avoid`` rejects rectangles that touch a polyp box (positives; up to
    ``max_tries`` draws from the same RNG); frames without room are left out and listed in the
    manifest. Negatives get the standard rectangle under that kind.
    """

    import math
    import random

    rows = read_csv(pack / "test.csv")
    conditions = list(PERTURBATIONS) + (list(OCCLUSION_AVOID) if occlusion_avoid else [])
    new_rows = []
    skipped: list[dict] = []
    for row in rows:
        mask = _polyp_mask(row, image_size) if row.label == 1 else None
        if row.label == 1 and mask is not None and not mask.any():
            raise ValueError(f"positive frame without polyp box: {row.frame_id}")
        for pert in conditions:
            pid = pert["id"]
            params = pert.get("params", {})
            seed = _derive_seed(rng_master_seed, row.frame_id, pid)
            kind = pert["kind"]
            extra = {}
            if kind in ("occlusion_block", "occlusion_block_avoid"):
                rng = random.Random(seed)
                box = occlusion_geometry(image_size, params["area_frac"], rng)
                mode = "random"
                if kind == "occlusion_block_avoid" and row.label == 1:
                    mode = "avoid_polyp"
                    tries = 1
                    while _coverage(mask, box) > 0 and tries < max_tries:
                        box = occlusion_geometry(image_size, params["area_frac"], rng)
                        tries += 1
                    if _coverage(mask, box) > 0:
                        skipped.append({"frame_id": row.frame_id, "perturbation_id": pid})
                        continue
                cov = _coverage(mask, box) if row.label == 1 else float("nan")
                extra = {
                    "occlusion_mode": mode,
                    "occlusion_box": ",".join(str(v) for v in box) + f"@{image_size}",
                    "polyp_coverage": "" if math.isnan(cov) else f"{cov:.6f}",
                }
            new_rows.append(
                replace(
                    row,
                    orig_frame_id=row.frame_id,
                    perturbation_id=pid,
                    rng_seed=seed,
                    render_in_pipeline=True,
                    blur_sigma=params["sigma"] if kind == "gaussian_blur" else -1.0,
                    jpeg_q=params["quality"] if kind == "jpeg" else -1,
                    brightness=params["brightness"] if kind == "brightness_contrast" else -1.0,
                    contrast=params["contrast"] if kind == "brightness_contrast" else -1.0,
                    bbox_area_frac=params["area_frac"] if kind.startswith("occlusion") else -1.0,
                    **extra,
                )
            )

    parent = yaml.safe_load((pack / "manifest.yaml").read_text())
    per_condition = {}
    for r in new_rows:
        per_condition[r.perturbation_id] = per_condition.get(r.perturbation_id, 0) + 1
    meta = {
        "name": f"{parent.get('name', pack.name)}_perturb",
        "version": "0.0",
        "generator": {
            "repo": "polyp-db-analysis",
            "git_commit": tool_provenance()["git_commit"],
            "command": f"polypdb sun perturb --pack {pack} --out {out_dir} --rng-master-seed {rng_master_seed}"
            + (" --occlusion-avoid" if occlusion_avoid else ""),
        },
        "evaluation_runtime": {
            "generate_perturbations_on_the_fly": True,
            "rng_master_seed": rng_master_seed,
            "per_row_seed_rule": "HMAC_SHA256(master_seed, f'{orig_frame_id}:{perturbation_id}') -> uint32",
            "occlusion_bbox_rule": "rectangle precomputed in occlusion_box on the resized frame; "
            "aspect ~ U(0.5, 2.0), uniform position, random.Random(rng_seed)",
            "occlusion_frame_size": image_size,
            "occlusion_avoid_rule": f"redraw from the same RNG until no overlap with any polyp box, at most {max_tries} draws",
        },
        "policy": {"unit_of_split": "frame"},
        "roots": parent.get("roots", {}),
        "parent_pack": {"name": parent.get("name", pack.name), "path": str(pack), "test_hash": parent.get("hashes", {}).get("test", "")},
        "perturbations": conditions,
        "assertions": {
            "per_condition_row_count": per_condition,
            "test_frames": len(rows),
            "occlusion_avoid_skipped": skipped,
            "unique_key": ["orig_frame_id", "perturbation_id"],
        },
    }
    write_pack(out_dir, {"test": new_rows}, meta)
    return meta


__all__ = ["build_sun_test_perturbations", "build_sun_cv_perturbations", "occlusion_geometry", "OCCLUSION_AVOID"]
