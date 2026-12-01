"""Phase 3 perturbation packs: extended battery, alternative occluders and an external test pack.

``build_sun_phase3_perturbations`` derives, for one cross-validation cell, a pack from the cell's
Phase 2 perturbation pack (same test frames). Anchor conditions are copied row for row from the
Phase 2 pack; the new conditions take their seed from the Phase 2 rule
HMAC_SHA256(master_seed, f"{frame_id}:{perturbation_id}") and every random parameter (motion angle,
mucosa donor frame and crop) is drawn here and stored. Compound conditions and the filled occluders
reuse the Phase 2 rectangle of the same frame, so they pair frame by frame with the black block.

``build_external_perturbations`` builds the condition set used on an external test pack (PolypGen),
with rectangles drawn by the Phase 2 geometry from the row seed.

Definitions: docs/revision/phase3_plan.md in colonoscopy-ssl-robustness (tag phase3-plan-v1).
"""

from __future__ import annotations

import random
from dataclasses import replace
from pathlib import Path

import yaml

from ..manifests.io import read_csv, write_pack
from ..manifests.provenance import tool_provenance
from .sun_perturbations import OCCLUSION_MODE, _derive_seed, occlusion_geometry

ANCHORS = ["clean", "blur_sigma_1p0", "jpeg_q_50", "occ_a0p10"]
SEVERITIES = (("0p05", 0.05), ("0p10", 0.10), ("0p20", 0.20))

PHASE3_CONDITIONS = (
    [{"id": a, "kind": "anchor"} for a in ANCHORS]
    + [{"id": f"blur_sigma_{t}", "kind": "gaussian_blur", "family": "blur_ext", "params": {"sigma": s}} for t, s in (("3p0", 3.0), ("4p0", 4.0))]
    + [
        {"id": f"bc_b{b}_c{c}", "kind": "brightness_contrast", "family": "bc_ext", "params": {"brightness": bv, "contrast": cv}}
        for b, c, bv, cv in (("0p4", "0p4", 0.4, 0.4), ("0p4", "0p6", 0.4, 0.6), ("0p6", "0p4", 0.6, 0.4))
    ]
    + [{"id": "bc_b0p6_c1p0", "kind": "brightness_contrast", "family": "component", "params": {"brightness": 0.6, "contrast": 1.0}}]
    + [{"id": f"motion_l{length:02d}", "kind": "motion_blur", "family": "motion", "params": {"length": length}} for length in (9, 15, 25)]
    + [
        {"id": "cmp_blur1p0_jpeg50", "kind": "compound", "family": "compound", "params": {"sigma": 1.0, "quality": 50}},
        {"id": "cmp_b0p6_jpeg50", "kind": "compound", "family": "compound", "params": {"brightness": 0.6, "quality": 50}},
        {"id": "cmp_blur1p0_occ0p10", "kind": "compound", "family": "compound", "params": {"sigma": 1.0, "box_from": "occ_a0p10"}},
    ]
    + [{"id": f"occfill_mean_a{t}", "kind": "occlusion_fill", "family": "occ_mean", "params": {"fill": "mean", "area_frac": f, "box_from": f"occ_a{t}"}} for t, f in SEVERITIES]
    + [{"id": f"occfill_mucosa_a{t}", "kind": "occlusion_fill", "family": "occ_mucosa", "params": {"fill": "mucosa", "area_frac": f, "box_from": f"occ_a{t}"}} for t, f in SEVERITIES]
)

EXTERNAL_CONDITIONS = (
    [{"id": "clean", "kind": "clean"}]
    + [{"id": f"blur_sigma_{t}", "kind": "gaussian_blur", "params": {"sigma": s}} for t, s in (("0p5", 0.5), ("1p0", 1.0), ("1p5", 1.5), ("2p0", 2.0))]
    + [{"id": f"occ_a{t}", "kind": "occlusion_block", "params": {"area_frac": f, "mode": OCCLUSION_MODE}} for t, f in SEVERITIES]
    + [{"id": f"occfill_mean_a{t}", "kind": "occlusion_fill", "params": {"fill": "mean", "area_frac": f}} for t, f in SEVERITIES]
)

_RESET = dict(blur_sigma=-1.0, jpeg_q=-1, brightness=-1.0, contrast=-1.0, bbox_area_frac=-1.0,
              occlusion_mode="", occlusion_box="", polyp_coverage="", motion_length="", motion_angle="",
              fill_source_path="", fill_box="")


def box_region(spec: str) -> tuple[int, int, int, int]:
    """Inclusive pixel region of a stored rectangle, clipped as ``ImageDraw.rectangle`` draws it."""

    coords, _, size_text = spec.partition("@")
    size = int(size_text)
    x0, y0, x1, y1 = (int(v) for v in coords.split(","))
    return max(0, x0), max(0, y0), min(size - 1, x1), min(size - 1, y1)


class _DonorPool:
    """Negative training frames of the cell, resized like the pipeline (bilinear to size x size)."""

    def __init__(self, rows, root: Path, size: int, dark_level: int, max_dark: float):
        self.rows = sorted((r for r in rows if r.label == 0), key=lambda r: r.frame_id)
        if not self.rows:
            raise ValueError("no negative training frames to draw mucosa patches from")
        self.root, self.size, self.dark_level, self.max_dark = root, size, dark_level, max_dark
        self._cache: dict[str, object] = {}

    def _array(self, row):
        import numpy as np
        from PIL import Image

        if row.frame_path not in self._cache:
            with Image.open(self.root / row.frame_path) as img:
                self._cache[row.frame_path] = np.asarray(img.convert("RGB").resize((self.size, self.size), Image.BILINEAR))
        return self._cache[row.frame_path]

    def draw(self, rng: random.Random, w: int, h: int, max_tries: int = 500):
        """Donor frame and top-left corner of a w x h crop with at most ``max_dark`` dark pixels."""

        for tries in range(1, max_tries + 1):
            row = self.rows[rng.randrange(len(self.rows))]
            dx, dy = rng.randint(0, self.size - w), rng.randint(0, self.size - h)
            crop = self._array(row)[dy:dy + h, dx:dx + w]
            if float((crop.max(axis=2) < self.dark_level).mean()) <= self.max_dark:
                return row, dx, dy, tries
        raise RuntimeError(f"no donor crop of {w}x{h} without dark pixels after {max_tries} draws")


def build_sun_phase3_perturbations(
    phase2_pack: Path,
    fold_pack: Path,
    out_dir: Path,
    rng_master_seed: int = 47,
    *,
    image_size: int = 224,
    dark_level: int = 20,
    max_dark: float = 0.01,
) -> dict:
    phase2_rows = read_csv(phase2_pack / "test.csv")
    by_key = {(r.frame_id, r.perturbation_id): r for r in phase2_rows}
    frames = [r for r in phase2_rows if r.perturbation_id == "clean"]
    parent = yaml.safe_load((phase2_pack / "manifest.yaml").read_text())
    root = Path(parent["roots"]["sun"])
    donors = _DonorPool(read_csv(fold_pack / "train.csv"), root, image_size, dark_level, max_dark)
    donor_tries: list[int] = []

    new_rows = []
    for clean in frames:
        fid = clean.frame_id
        base = replace(clean, **_RESET)
        for cond in PHASE3_CONDITIONS:
            pid, kind, params = cond["id"], cond["kind"], cond.get("params", {})
            if kind == "anchor":
                new_rows.append(by_key[(fid, pid)])
                continue
            seed = _derive_seed(rng_master_seed, fid, pid)
            row = replace(base, perturbation_id=pid, rng_seed=seed, render_in_pipeline=True)
            if kind == "gaussian_blur":
                row = replace(row, blur_sigma=params["sigma"])
            elif kind == "brightness_contrast":
                row = replace(row, brightness=params["brightness"], contrast=params["contrast"])
            elif kind == "motion_blur":
                angle = random.Random(seed).uniform(0.0, 180.0)
                row = replace(row, motion_length=str(params["length"]), motion_angle=f"{angle:.6f}")
            elif kind == "compound":
                row = replace(row, blur_sigma=params.get("sigma", -1.0), jpeg_q=params.get("quality", -1),
                              brightness=params.get("brightness", -1.0))
                if "box_from" in params:
                    src = by_key[(fid, params["box_from"])]
                    row = replace(row, bbox_area_frac=src.bbox_area_frac, occlusion_mode=src.occlusion_mode,
                                  occlusion_box=src.occlusion_box, polyp_coverage=src.polyp_coverage)
            elif kind == "occlusion_fill":
                src = by_key[(fid, params["box_from"])]
                row = replace(row, bbox_area_frac=src.bbox_area_frac, occlusion_mode=f"{src.occlusion_mode}_fill_{params['fill']}",
                              occlusion_box=src.occlusion_box, polyp_coverage=src.polyp_coverage)
                if params["fill"] == "mucosa":
                    x0, y0, x1, y1 = box_region(src.occlusion_box)
                    donor, dx, dy, tries = donors.draw(random.Random(seed), x1 - x0 + 1, y1 - y0 + 1)
                    donor_tries.append(tries)
                    row = replace(row, fill_source_path=donor.frame_path, fill_box=f"{dx},{dy}@{image_size}")
            else:  # pragma: no cover - catalogue is fixed above
                raise ValueError(kind)
            new_rows.append(row)

    per_condition: dict[str, int] = {}
    for r in new_rows:
        per_condition[r.perturbation_id] = per_condition.get(r.perturbation_id, 0) + 1
    meta = {
        "name": f"{fold_pack.name}_perturb3",
        "version": "0.0",
        "generator": {
            "repo": "polyp-db-analysis",
            "git_commit": tool_provenance()["git_commit"],
            "command": f"polypdb sun perturb3 --phase2-pack {phase2_pack} --fold-pack {fold_pack} --out {out_dir} --rng-master-seed {rng_master_seed}",
        },
        "evaluation_runtime": {
            "generate_perturbations_on_the_fly": True,
            "rng_master_seed": rng_master_seed,
            "per_row_seed_rule": "HMAC_SHA256(master_seed, f'{orig_frame_id}:{perturbation_id}') -> uint32",
            "anchors": "rows copied from the Phase 2 pack of the same cell",
            "motion_rule": "angle ~ random.Random(rng_seed).uniform(0, 180) degrees, stored in motion_angle",
            "fill_rule": "box of the occ_a<severity> row of the same frame; mean = per-channel mean of the resized frame; "
            "mucosa = crop of a negative training frame of the cell (donor and crop drawn from random.Random(rng_seed), "
            f"redrawn while more than {max_dark:.0%} of the crop has all channels below {dark_level})",
            "compound_order": "blur, brightness/contrast, black box, JPEG",
            "frame_size": image_size,
        },
        "policy": {"unit_of_split": "frame"},
        "roots": parent.get("roots", {}),
        "parent_pack": {"name": parent.get("name"), "path": str(phase2_pack), "test_hash": parent.get("hashes", {}).get("test", "")},
        "donor_pack": {"name": fold_pack.name, "split": "train", "negative_frames": len(donors.rows)},
        "perturbations": PHASE3_CONDITIONS,
        "assertions": {
            "per_condition_row_count": per_condition,
            "test_frames": len(frames),
            "donor_draws_max": max(donor_tries) if donor_tries else 0,
            "donor_draws_mean": (sum(donor_tries) / len(donor_tries)) if donor_tries else 0.0,
            "unique_key": ["orig_frame_id", "perturbation_id"],
        },
    }
    write_pack(out_dir, {"test": new_rows}, meta)
    return meta


def build_external_perturbations(pack: Path, out_dir: Path, rng_master_seed: int = 47, *, image_size: int = 224) -> dict:
    rows = read_csv(pack / "test.csv")
    new_rows = []
    for clean in rows:
        fid = clean.frame_id
        base = replace(clean, **_RESET)
        for cond in EXTERNAL_CONDITIONS:
            pid, kind, params = cond["id"], cond["kind"], cond.get("params", {})
            seed = _derive_seed(rng_master_seed, fid, pid)
            row = replace(base, orig_frame_id=fid, perturbation_id=pid, rng_seed=seed, render_in_pipeline=True)
            if kind == "gaussian_blur":
                row = replace(row, blur_sigma=params["sigma"])
            elif kind in ("occlusion_block", "occlusion_fill"):
                # Same geometry and seed for the black block and the mean fill of a severity.
                box_seed = _derive_seed(rng_master_seed, fid, f"occ_a{pid.rsplit('_a', 1)[1]}")
                box = occlusion_geometry(image_size, params["area_frac"], random.Random(box_seed))
                mode = "random" if kind == "occlusion_block" else "random_fill_mean"
                row = replace(row, bbox_area_frac=params["area_frac"], occlusion_mode=mode,
                              occlusion_box=",".join(str(v) for v in box) + f"@{image_size}")
            new_rows.append(row)
    parent = yaml.safe_load((pack / "manifest.yaml").read_text())
    per_condition: dict[str, int] = {}
    for r in new_rows:
        per_condition[r.perturbation_id] = per_condition.get(r.perturbation_id, 0) + 1
    meta = {
        "name": f"{parent.get('name', pack.name)}_perturb3",
        "version": "0.0",
        "generator": {
            "repo": "polyp-db-analysis",
            "git_commit": tool_provenance()["git_commit"],
            "command": f"polypdb external perturb3 --pack {pack} --out {out_dir} --rng-master-seed {rng_master_seed}",
        },
        "evaluation_runtime": {
            "generate_perturbations_on_the_fly": True,
            "rng_master_seed": rng_master_seed,
            "per_row_seed_rule": "HMAC_SHA256(master_seed, f'{orig_frame_id}:{perturbation_id}') -> uint32",
            "occlusion_bbox_rule": "occlusion_geometry on the resized frame from random.Random(seed of occ_a<severity>); "
            "occfill_mean uses the same rectangle filled with the per-channel frame mean",
            "frame_size": image_size,
        },
        "policy": {"unit_of_split": "frame"},
        "roots": parent.get("roots", {}),
        "parent_pack": {"name": parent.get("name"), "path": str(pack), "test_hash": parent.get("hashes", {}).get("test", "")},
        "perturbations": EXTERNAL_CONDITIONS,
        "assertions": {"per_condition_row_count": per_condition, "test_frames": len(rows), "unique_key": ["orig_frame_id", "perturbation_id"]},
    }
    write_pack(out_dir, {"test": new_rows}, meta)
    return meta


__all__ = ["PHASE3_CONDITIONS", "EXTERNAL_CONDITIONS", "build_sun_phase3_perturbations", "build_external_perturbations", "box_region"]
