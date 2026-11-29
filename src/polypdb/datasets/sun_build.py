from __future__ import annotations

"""Build manifest pack for the SUN dataset."""

from pathlib import Path
from typing import Callable, Dict, List, Any
import logging
from itertools import combinations
from collections import Counter

from ..manifests.core import ManifestRow, pick_k, hmac_rank
from ..manifests.provenance import tool_provenance
from ..manifests.io import write_pack

logger = logging.getLogger(__name__)

Index = Dict[str, Dict[str, Any]]
Indexer = Callable[[Path], Index]


def _shape_to_morphology(value: Any) -> str:
    """Map raw shape or Paris codes to manifest morphology labels.

    Returns "flat", "polypoid", or an empty string when the value cannot be
    classified.
    """

    if value is None:
        return ""
    s = str(value).strip().lower()
    if not s:
        return ""

    flat = {"iia", "iib", "iic", "iii", "flat", "depressed"}
    polypoid = {
        "is",
        "isp",
        "ip",
        "sessile",
        "pedunculated",
        "semipedunculated",
        "polypoid",
    }

    if s in flat or "flat" in s or "depress" in s:
        return "flat"
    if s in polypoid:
        return "polypoid"
    return ""


def _default_indexer(root: Path) -> Index:
    """Return a case → frame mapping for a canonical SUN dataset.

    The canonical layout produced by :mod:`polypdb.preprocess.sun` stores
    frame‑level metadata in ``manifests/frames.parquet``.  This function parses
    that file and returns the structure expected by :func:`build_sun_full`:

    ``{case_id: {"label": int, "frames": [{...}]}}``

    Only a minimal subset of fields is extracted so that the resulting manifest
    contains the frame path (relative to ``root``), label, and size information.
    Missing width/height values are filled by probing the image files when
    possible; otherwise ``-1`` is used.
    """

    import pandas as pd
    from PIL import Image

    frames_path = root / "manifests" / "frames.parquet"
    if not frames_path.exists():
        raise FileNotFoundError(f"Cannot locate frames metadata: {frames_path}")

    df = pd.read_parquet(frames_path)

    cases_path = root / "manifests" / "cases.parquet"
    case_morph: Dict[str, str] = {}
    if cases_path.exists():
        cases_df = pd.read_parquet(cases_path)
        if "global_case_id" in cases_df.columns:
            shape_col = None
            if "shape" in cases_df.columns:
                shape_col = "shape"
            elif "paris_class" in cases_df.columns:
                shape_col = "paris_class"
            if shape_col:
                for row in cases_df[["global_case_id", shape_col]].itertuples(index=False):
                    cid = str(getattr(row, "global_case_id"))
                    case_morph[cid] = _shape_to_morphology(getattr(row, shape_col))

    index: Index = {}
    for case_id, group in df.groupby("global_case_id"):
        frames: List[Dict[str, Any]] = []
        label = 1 if bool(group["has_polyp"].iloc[0]) else 0

        for row in group.itertuples(index=False):
            frame_path = getattr(row, "img_path", None)
            if frame_path is None:
                # fall back to global_frame_id with jpeg extension
                frame_path = f"images/{row.global_frame_id}.jpg"

            width = getattr(row, "WIDTH", getattr(row, "width", -1))
            height = getattr(row, "HEIGHT", getattr(row, "height", -1))
            if (width is None or width <= 0 or height is None or height <= 0):
                try:
                    with Image.open(root / frame_path) as im:
                        width, height = im.size
                except Exception:  # pragma: no cover - best effort
                    width, height = -1, -1

            frame_index = -1
            gfid = getattr(row, "global_frame_id", "")
            if gfid:
                try:
                    frame_index = int(str(gfid).split(".")[-1])
                except ValueError:
                    frame_index = -1

            morphology = getattr(row, "morphology", getattr(row, "paris_class", ""))
            if morphology is None or (hasattr(morphology, "__float__") and pd.isna(morphology)):
                morphology = ""
            morphology = _shape_to_morphology(morphology) or case_morph.get(str(case_id), "")

            source_video = getattr(row, "source_video", "")

            frames.append(
                {
                    "frame_path": Path(frame_path).as_posix(),
                    "frame_index": int(frame_index),
                    "width": int(width) if width is not None else -1,
                    "height": int(height) if height is not None else -1,
                    "morphology": morphology,
                    "source_video": source_video,
                }
            )

        index[str(case_id)] = {"label": label, "frames": frames}

    return index


def _split_cases(case_ids: List[str]) -> tuple[List[str], List[str], List[str]]:
    train = case_ids[:70]
    val = case_ids[70:85]
    test = case_ids[85:100]
    return train, val, test


def _split_by_ratio(case_ids: List[str]) -> tuple[List[str], List[str], List[str]]:
    """Split ``case_ids`` into train/val/test using 70/15/15 ratios."""

    n = len(case_ids)
    n_train = round(n * 0.7)
    n_val = round(n * 0.15)
    n_test = n - n_train - n_val
    train = case_ids[:n_train]
    val = case_ids[n_train : n_train + n_val]
    test = case_ids[n_train + n_val : n_train + n_val + n_test]
    return train, val, test


def _split_targets(total: int) -> Dict[str, int]:
    """Return exact train/val/test counts for ``total`` items."""

    n_train = round(total * 0.7)
    n_val = round(total * 0.15)
    n_test = total - n_train - n_val
    return {"train": n_train, "val": n_val, "test": n_test}


def _draw_ids(case_ids: List[str], targets: Dict[str, int]) -> tuple[List[str], List[str], List[str]]:
    """Draw exact numbers of ``case_ids`` according to ``targets``."""

    total_requested = sum(targets.values())
    if total_requested > len(case_ids):  # pragma: no cover - safety check
        raise ValueError("split targets exceed available case ids")
    n_train = targets.get("train", 0)
    n_val = targets.get("val", 0)
    n_test = targets.get("test", 0)
    train = case_ids[:n_train]
    val = case_ids[n_train : n_train + n_val]
    test = case_ids[n_train + n_val : n_train + n_val + n_test]
    return train, val, test


def _compute_assertions(
    splits: Dict[str, List[ManifestRow]],
    frames_per_case: int,
    *,
    verify: bool = True,
) -> Dict[str, Any]:
    """Compute split integrity assertions.

    Parameters
    ----------
    splits:
        Mapping of split name to manifest rows.
    frames_per_case:
        Expected number of frames per case.
    verify:
        When ``True`` raise ``AssertionError`` if invariants are not met.
    """

    case_sets = {s: {r.case_id for r in rows} for s, rows in splits.items()}
    no_case_leak = all(
        case_sets[a].isdisjoint(case_sets[b])
        for a, b in combinations(case_sets, 2)
    )
    if not no_case_leak:
        logger.debug("Case leakage across splits detected: %s", case_sets)
        if verify:
            raise AssertionError("case leakage across splits")

    split_counts: Dict[str, Dict[str, int]] = {}
    for split, rows in splits.items():
        pos_cases = len({r.case_id for r in rows if r.label == 1})
        neg_cases = len({r.case_id for r in rows if r.label == 0})
        split_counts[split] = {
            "pos_cases": pos_cases,
            "neg_cases": neg_cases,
            "frames": len(rows),
        }
    total_pos = sum(c["pos_cases"] for c in split_counts.values())
    total_neg = sum(c["neg_cases"] for c in split_counts.values())
    pos_targets = _split_targets(total_pos)
    neg_targets = _split_targets(total_neg)

    expected: Dict[str, Dict[str, int]] = {}
    for split in split_counts.keys():
        exp_pos = pos_targets.get(split, 0)
        exp_neg = neg_targets.get(split, 0)
        expected[split] = {
            "pos_cases": exp_pos,
            "neg_cases": exp_neg,
            "frames": frames_per_case * (exp_pos + exp_neg),
        }

    mismatches: Dict[str, Dict[str, tuple[int, int]]] = {}
    for split, counts in split_counts.items():
        split_mismatches = {
            k: (counts[k], expected[split][k])
            for k in counts
            if counts[k] != expected[split][k]
        }
        if split_mismatches:
            mismatches[split] = split_mismatches

    balanced = all(
        counts["pos_cases"] == counts["neg_cases"]
        for counts in split_counts.values()
    )
    if mismatches:
        logger.debug("Split target mismatches detected: %s", mismatches)
    if not balanced:
        logger.debug("Split counts not balanced: %s", split_counts)
    if verify and (mismatches or not balanced):
        raise AssertionError("split counts do not meet targets")

    case_frame_counts = Counter()
    for rows in splits.values():
        for r in rows:
            case_frame_counts[r.case_id] += 1
    exceptions = sorted(
        cid for cid, cnt in case_frame_counts.items() if cnt != frames_per_case
    )
    if exceptions:
        logger.debug("Cases with unexpected frame counts: %s", exceptions)
        if verify:
            raise AssertionError("cases do not have expected number of frames")

    assertions: Dict[str, Any] = {
        "no_case_leakage_across_splits": no_case_leak,
        "split_targets_met": split_counts,
        "all_cases_have_33_frames": True if not exceptions else exceptions,
    }
    if mismatches:
        assertions["split_target_mismatches"] = mismatches
    return assertions


def _allocate_negative_cases(
    neg_cases: Dict[str, Dict[str, Any]],
    seed: int,
    frames_per_case: int,
    *,
    targets: Dict[str, int] | None = None,
    verify: bool = True,
    cap_frac: float = 0.4,
    min_sources: int = 3,
) -> tuple[
    Dict[str, Dict[str, Any]],
    Dict[str, List[str]],
    List[Dict[str, Any]],
    Dict[str, int],
    Dict[str, int],
]:
    """Chunk and allocate negative cases to splits without leakage.

    Returns the virtual negative cases mapping, the split membership of their
    identifiers, ``neg_sources`` metadata entries, counts of original negative
    cases per split, and the (possibly adjusted) split targets.
    """

    if targets is None:
        targets = {"train": 70, "val": 15, "test": 15}

    # Partition each negative case into contiguous chunks of ``frames_per_case``
    # frames and rank the cases/chunks deterministically.
    chunks_by_case: Dict[str, List[Dict[str, Any]]] = {}
    for cid, case in neg_cases.items():
        frames = case["frames"]
        num_chunks = len(frames) // frames_per_case
        if num_chunks == 0:
            continue
        case_chunks: List[Dict[str, Any]] = []
        for idx in range(num_chunks):
            start = idx * frames_per_case
            end = start + frames_per_case
            start_idx = int(frames[start].get("frame_index", start))
            end_idx = int(frames[end - 1].get("frame_index", end - 1))
            case_chunks.append(
                {
                    "chunk_idx": idx,
                    "frames": frames[start:end],
                    "start": start_idx,
                    "end": end_idx,
                }
            )
        chunks_by_case[cid] = case_chunks

    total_available = sum(len(v) for v in chunks_by_case.values())
    target_total = sum(targets.values())
    if total_available < target_total:
        factor = total_available / target_total if target_total else 0
        train = int(round(targets["train"] * factor))
        val = int(round(targets["val"] * factor))
        targets = {"train": train, "val": val, "test": total_available - train - val}

    caps = {s: max(1, int(targets[s] * cap_frac)) for s in targets}
    remaining = dict(targets)

    ranked_cases = sorted(
        chunks_by_case.keys(), key=lambda c: (hmac_rank(seed, c), c)
    )

    virtual_cases: Dict[str, Dict[str, Any]] = {}
    split_ids: Dict[str, List[str]] = {s: [] for s in targets}
    split_sources: Dict[str, set[str]] = {s: set() for s in targets}
    per_source_counts: Dict[str, Dict[str, int]] = {s: {} for s in targets}

    for cid in ranked_cases:
        chunks = chunks_by_case[cid]
        ranked_chunks = sorted(
            chunks,
            key=lambda ch: (hmac_rank(seed, f"{cid}/{ch['chunk_idx']}") , ch["chunk_idx"]),
        )
        for split in ("train", "val", "test"):
            if remaining[split] <= 0:
                continue
            allowed = min(len(ranked_chunks), remaining[split], caps[split])
            if allowed <= 0:
                continue
            for ch in ranked_chunks[:allowed]:
                vid = f"{cid}_v{ch['chunk_idx']:03d}"
                virtual_cases[vid] = {
                    "label": 0,
                    "frames": ch["frames"],
                    "synthetic_case_id": vid,
                    "source_case_id": cid,
                    "chunk_start": ch["start"],
                    "chunk_end": ch["end"],
                }
                split_ids[split].append(vid)
            remaining[split] -= allowed
            split_sources[split].add(cid)
            per_source_counts[split][cid] = allowed
            break
        if all(r == 0 for r in remaining.values()):
            break

    if verify and any(r > 0 for r in remaining.values()):
        raise AssertionError("negative targets not met")

    for split, counts in per_source_counts.items():
        if verify and any(v > caps[split] for v in counts.values()):
            raise AssertionError("per-source cap exceeded")
        if verify and targets.get(split, 0) > 0 and len(split_sources[split]) < min_sources:
            raise AssertionError("fewer than 3 negative sources assigned")

    seen: set[str] = set()
    for srcs in split_sources.values():
        if verify and not seen.isdisjoint(srcs):
            raise AssertionError("negative case leakage across splits")
        seen.update(srcs)

    neg_sources_meta: List[Dict[str, Any]] = []
    for split in ("train", "val", "test"):
        for cid in split_sources[split]:
            vids = [vid for vid in split_ids[split] if vid.startswith(f"{cid}_v")]
            spans = [
                [virtual_cases[vid]["chunk_start"], virtual_cases[vid]["chunk_end"]]
                for vid in vids
            ]
            neg_sources_meta.append(
                {
                    "source_case_id": cid,
                    "split": split,
                    "synthetic_case_ids": vids,
                    "chunk_spans": spans,
                }
            )
    neg_sources_meta.sort(key=lambda x: (x["source_case_id"], x["split"]))

    source_counts = {s: len(split_sources[s]) for s in targets}

    return virtual_cases, split_ids, neg_sources_meta, source_counts, targets


def build_sun_full(
    sun_root: Path,
    out_dir: Path,
    seed: int,
    frames_per_case: int = 33,
    *,
    indexer: Indexer | None = None,
    verify: bool = True,
) -> None:
    """Build a full SUN manifest pack.

    Parameters
    ----------
    sun_root:
        Path to the SUN dataset root.
    out_dir:
        Directory where the manifest pack will be written.
    seed:
        Seed used for deterministic selection of cases and frames.
    frames_per_case:
        Number of frames to retain per case (default: 33).
    indexer:
        Optional custom indexer returning the SUN case mapping.  If omitted a
        placeholder ``index_sun`` implementation is used which must be
        overridden in tests or by consumers.
    """

    if indexer is None:
        indexer = _default_indexer

    index = indexer(sun_root)

    # Separate positive and negative cases from the index.  Negatives are
    # further split into virtual cases deterministically with per‑source
    # exclusivity across splits.

    pos_cases = {cid: case for cid, case in index.items() if case.get("label") == 1}
    neg_cases = {cid: case for cid, case in index.items() if case.get("label") == 0}

    (
        virtual_neg_cases,
        neg_split_ids,
        neg_sources_meta,
        neg_source_counts,
        neg_targets,
    ) = _allocate_negative_cases(
        neg_cases, seed, frames_per_case, verify=verify
    )

    index = {**pos_cases, **virtual_neg_cases}

    logger.debug(
        "Positive cases available: %d, negative cases available: %d",
        len(pos_cases),
        len(virtual_neg_cases),
    )

    pos_ids = sorted(pos_cases.keys())
    pos_selected = pick_k(pos_ids, seed, min(100, len(pos_ids)), key=lambda x: x)

    logger.debug("Selected positive cases: %d", len(pos_selected))

    pos_train, pos_val, pos_test = _split_cases(pos_selected)

    split_case_ids = {
        "train": pos_train + neg_split_ids["train"],
        "val": pos_val + neg_split_ids["val"],
        "test": pos_test + neg_split_ids["test"],
    }

    split_membership = {
        "train": {"pos_cases": pos_train, "neg_cases": neg_split_ids["train"]},
        "val": {"pos_cases": pos_val, "neg_cases": neg_split_ids["val"]},
        "test": {"pos_cases": pos_test, "neg_cases": neg_split_ids["test"]},
    }

    logger.debug("split_case_ids: %s", split_case_ids)
    logger.debug("split_membership: %s", split_membership)

    splits: Dict[str, List[ManifestRow]] = {"train": [], "val": [], "test": []}

    for split, case_ids in split_case_ids.items():
        for case_id in case_ids:
            case = index[case_id]
            frames = pick_k(
                case["frames"], seed, frames_per_case, key=lambda r: r["frame_path"]
            )
            for frame in frames:
                frame_id = f"{case_id}/{frame['frame_path']}"
                splits[split].append(
                    ManifestRow(
                        dataset="SUN",
                        split=split,
                        case_id=case_id,
                        frame_id=frame_id,
                        frame_path=frame["frame_path"],
                        label=case["label"],
                        store_id="sun",
                        morphology=frame.get("morphology", ""),
                        source_video=frame.get("source_video", ""),
                        frame_index=int(frame.get("frame_index", -1)),
                        width=int(frame.get("width", -1)),
                        height=int(frame.get("height", -1)),
                        synthetic_case_id=case.get("synthetic_case_id", ""),
                        source_case_id=case.get("source_case_id", case_id),
                        chunk_start=int(case.get("chunk_start", -1)),
                        chunk_end=int(case.get("chunk_end", -1)),
                        split_unit="case",
                        synthetic_case=bool(case.get("synthetic_case_id")),
                    )
                )
    assertions = _compute_assertions(splits, frames_per_case, verify=verify)
    neg_targets_actual = {s: len(ids) for s, ids in neg_split_ids.items()}
    assertions["negative_case_targets"] = {
        "expected": neg_targets,
        "actual": neg_targets_actual,
    }
    assertions["no_negative_case_leakage"] = True
    assertions["neg_sources_per_split"] = neg_source_counts

    command = (
        f"polypdb sun build --root {sun_root} --out {out_dir} "
        f"--seed {seed} --frames-per-case {frames_per_case}"
    )
    git_commit = tool_provenance()["git_commit"]

    meta = {
        "name": "sun-full",
        "version": "0.0",
        "generator": {
            "repo": "polyp-db-analysis",
            "git_commit": git_commit,
            "command": command,
            "seed": seed,
        },
        "policy": {
            "unit_of_split": "case",
            "negative_split_unit": "case",
            "frames_per_case": frames_per_case,
            "balance": "cases_pos=70,cases_neg=70",
            "selection": "hmac_sha256(case_id,seed)",
        },
        "frame_sampling": {
            "selection": "hmac_sha256(frame_path,salt)",
            "path_normalization": "posix,no-leading-slash,single-slash",
            "path_is_relative_to": "roots.sun",
            "salt_id": f"seed-{seed}",
            "tie_break": "frame_path",
            "frames_per_case": frames_per_case,
            "resampled_with_replacement": False,
        },
        "roots": {"sun": str(sun_root)},
        "assertions": assertions,
        "splits": split_membership,
    }

    if neg_sources_meta:
        meta["neg_sources"] = neg_sources_meta

    write_pack(out_dir, splits, meta)


def build_sun_morphology(
    sun_root: Path,
    out_dir: Path,
    seed: int,
    frames_per_case: int = 33,
    *,
    indexer: Indexer | None = None,
    verify: bool = True,
) -> None:
    """Build a SUN manifest pack stratified by morphology."""

    if indexer is None:
        indexer = _default_indexer

    index = indexer(sun_root)

    pos_cases: Dict[str, Dict[str, Any]] = {}
    neg_cases: Dict[str, Dict[str, Any]] = {}
    flat_ids: List[str] = []
    polypoid_ids: List[str] = []

    for cid, case in index.items():
        if case.get("label") == 1:
            morph = ""
            for f in case["frames"]:
                m = f.get("morphology", "")
                if m:
                    morph = m
                    break
            case = dict(case)
            case["morphology"] = morph
            pos_cases[cid] = case
            if morph == "flat":
                flat_ids.append(cid)
            else:
                polypoid_ids.append(cid)
        else:
            neg_cases[cid] = case

    logger.debug(
        "Initial counts - flat positives: %d, polypoid positives: %d, negatives: %d",
        len(flat_ids),
        len(polypoid_ids),
        len(neg_cases),
    )

    (
        virtual_neg_cases,
        neg_split_ids,
        neg_sources_meta,
        neg_source_counts,
        neg_targets,
    ) = _allocate_negative_cases(
        neg_cases, seed, frames_per_case, verify=verify
    )

    index = {**pos_cases, **virtual_neg_cases}

    logger.debug(
        "Positive cases available - flat: %d, polypoid: %d; negative cases available: %d",
        len(flat_ids),
        len(polypoid_ids),
        len(virtual_neg_cases),
    )

    flat_selected = pick_k(sorted(flat_ids), seed, len(flat_ids), key=lambda x: x)
    polyp_selected = pick_k(sorted(polypoid_ids), seed, len(polypoid_ids), key=lambda x: x)

    logger.debug(
        "Selected cases - flat: %d, polypoid: %d", len(flat_selected), len(polyp_selected)
    )

    flat_targets = _split_targets(len(flat_selected))
    polyp_targets = _split_targets(len(polyp_selected))

    logger.debug(
        "Split targets - flat: %s, polypoid: %s, negatives: %s",
        flat_targets,
        polyp_targets,
        neg_targets,
    )

    flat_train, flat_val, flat_test = _draw_ids(flat_selected, flat_targets)
    polyp_train, polyp_val, polyp_test = _draw_ids(polyp_selected, polyp_targets)

    split_case_ids = {
        "train": flat_train + polyp_train + neg_split_ids["train"],
        "val": flat_val + polyp_val + neg_split_ids["val"],
        "test": flat_test + polyp_test + neg_split_ids["test"],
    }

    split_membership = {
        "train": {
            "pos_flat_cases": flat_train,
            "pos_polypoid_cases": polyp_train,
            "neg_cases": neg_split_ids["train"],
        },
        "val": {
            "pos_flat_cases": flat_val,
            "pos_polypoid_cases": polyp_val,
            "neg_cases": neg_split_ids["val"],
        },
        "test": {
            "pos_flat_cases": flat_test,
            "pos_polypoid_cases": polyp_test,
            "neg_cases": neg_split_ids["test"],
        },
    }

    logger.debug("split_case_ids: %s", split_case_ids)
    logger.debug("split_membership: %s", split_membership)

    splits: Dict[str, List[ManifestRow]] = {"train": [], "val": [], "test": []}

    for split, case_ids in split_case_ids.items():
        for case_id in case_ids:
            case = index[case_id]
            frames = pick_k(
                case["frames"], seed, frames_per_case, key=lambda r: r["frame_path"]
            )
            for frame in frames:
                frame_id = f"{case_id}/{frame['frame_path']}"
                splits[split].append(
                    ManifestRow(
                        dataset="SUN",
                        split=split,
                        case_id=case_id,
                        frame_id=frame_id,
                        frame_path=frame["frame_path"],
                        label=case["label"],
                        store_id="sun",
                        morphology=frame.get("morphology", ""),
                        source_video=frame.get("source_video", ""),
                        frame_index=int(frame.get("frame_index", -1)),
                        width=int(frame.get("width", -1)),
                        height=int(frame.get("height", -1)),
                        synthetic_case_id=case.get("synthetic_case_id", ""),
                        source_case_id=case.get("source_case_id", case_id),
                        chunk_start=int(case.get("chunk_start", -1)),
                        chunk_end=int(case.get("chunk_end", -1)),
                        split_unit="case",
                        synthetic_case=bool(case.get("synthetic_case_id")),
                    )
                )
    assertions = _compute_assertions(splits, frames_per_case, verify=verify)
    neg_targets_actual = {s: len(ids) for s, ids in neg_split_ids.items()}
    assertions["negative_case_targets"] = {
        "expected": neg_targets,
        "actual": neg_targets_actual,
    }
    assertions["no_negative_case_leakage"] = True
    assertions["neg_sources_per_split"] = neg_source_counts

    neg_sources = neg_sources_meta

    morph_map: Dict[str, str] = {}
    split_morph_counts: Dict[str, Dict[str, int]] = {}
    overall_counts = {
        "flat_cases": 0,
        "polypoid_cases": 0,
        "flat_frames": 0,
        "polypoid_frames": 0,
    }
    morph_targets_actual: Dict[str, Dict[str, int]] = {}

    for split, rows in splits.items():
        flat_case_set: set[str] = set()
        polyp_case_set: set[str] = set()
        flat_frames = 0
        polyp_frames = 0
        for r in rows:
            if r.label == 1 and r.morphology:
                morph_map.setdefault(r.case_id, r.morphology)
                if r.morphology == "flat":
                    flat_case_set.add(r.case_id)
                    flat_frames += 1
                elif r.morphology == "polypoid":
                    polyp_case_set.add(r.case_id)
                    polyp_frames += 1
        split_morph_counts[split] = {
            "flat_cases": len(flat_case_set),
            "polypoid_cases": len(polyp_case_set),
            "flat_frames": flat_frames,
            "polypoid_frames": polyp_frames,
        }
        morph_targets_actual[split] = {
            "flat": len(flat_case_set),
            "polypoid": len(polyp_case_set),
        }
        overall_counts["flat_cases"] += len(flat_case_set)
        overall_counts["polypoid_cases"] += len(polyp_case_set)
        overall_counts["flat_frames"] += flat_frames
        overall_counts["polypoid_frames"] += polyp_frames

    morph_counts = {"overall": overall_counts, **split_morph_counts}

    expected_morph_targets = {
        "train": {"flat": flat_targets["train"], "polypoid": polyp_targets["train"]},
        "val": {"flat": flat_targets["val"], "polypoid": polyp_targets["val"]},
        "test": {"flat": flat_targets["test"], "polypoid": polyp_targets["test"]},
    }
    logger.debug("Morphology targets actual: %s", morph_targets_actual)
    logger.debug("Expected morphology targets: %s", expected_morph_targets)
    if morph_targets_actual != expected_morph_targets:
        logger.debug(
            "Morphology targets mismatch: expected %s, actual %s",
            expected_morph_targets,
            morph_targets_actual,
        )
        if verify:
            raise AssertionError("morphology targets not met")
    assertions["morphology_targets"] = {
        "expected": expected_morph_targets,
        "actual": morph_targets_actual,
    }

    command = (
        f"polypdb sun morph --root {sun_root} --out {out_dir} "
        f"--seed {seed} --frames-per-case {frames_per_case}"
    )
    git_commit = tool_provenance()["git_commit"]

    meta = {
        "name": "sun-morphology",
        "version": "0.0",
        "generator": {
            "repo": "polyp-db-analysis",
            "git_commit": git_commit,
            "command": command,
            "seed": seed,
        },
        "policy": {
            "unit_of_split": "case",
            "negative_split_unit": "case",
            "frames_per_case": frames_per_case,
            "balance": "cases_pos=70,cases_neg=70,stratify=morphology",
            "selection": "hmac_sha256(case_id,seed)",
        },
        "row_schema": {
            "fields": [
                {"name": "dataset", "type": "string", "desc": "constant 'sun'"},
                {"name": "split", "type": "string", "desc": "train|val|test (by case)"},
                {"name": "case_id", "type": "string"},
                {"name": "frame_id", "type": "string"},
                {"name": "frame_path", "type": "path"},
                {"name": "label", "type": "int", "desc": "0=neg, 1=pos"},
                {
                    "name": "morphology",
                    "type": "string",
                    "enum": ["flat", "polypoid"],
                    "nullable": True,
                },
                {"name": "width", "type": "int"},
                {"name": "height", "type": "int"},
                {"name": "split_unit", "type": "string", "desc": "case"},
                {"name": "synthetic_case", "type": "bool", "desc": "true for virtual negatives"},
                {"name": "source_case_id", "type": "string", "nullable": True},
                {"name": "chunk_start", "type": "int", "nullable": True},
                {"name": "chunk_end", "type": "int", "nullable": True},
            ]
        },
        "frame_sampling": {
            "selection": "hmac_sha256(frame_path,salt)",
            "path_normalization": "posix,no-leading-slash,single-slash",
            "path_is_relative_to": "roots.sun",
            "salt_id": f"seed-{seed}",
            "tie_break": "frame_path",
            "frames_per_case": frames_per_case,
            "resampled_with_replacement": False,
        },
        "roots": {"sun": str(sun_root)},
        "assertions": assertions,
        "morphology_map": morph_map,
        "morphology_counts": morph_counts,
        "splits": split_membership,
    }

    if neg_sources:
        meta["neg_sources"] = neg_sources

    write_pack(out_dir, splits, meta)


__all__ = ["build_sun_full", "build_sun_morphology"]


# ---------------------------------------------------------------------------
# Recording-grouped k-fold packs
# ---------------------------------------------------------------------------

_RECORDING_RE = r"^case_[MF]_(\d+_[0-9A-Za-z]+)_"


def _default_recordings(root: Path) -> Dict[str, str]:
    """Return ``case_id -> recording id`` from the original frame names.

    SUN keeps the original file name of every frame in ``source_frame_id``
    (``case_M_<timestamp>_<recording id>_...``); the timestamp and id are constant
    within a case and identify one colonoscopy recording, i.e. one patient.
    """

    import pandas as pd

    df = pd.read_parquet(root / "manifests" / "frames.parquet", columns=["global_case_id", "source_frame_id"])
    df["recording"] = df["source_frame_id"].astype(str).str.extract(_RECORDING_RE)[0]
    out: Dict[str, str] = {}
    for case_id, group in df.groupby("global_case_id"):
        values = sorted(set(group["recording"].dropna()))
        if len(values) != 1:
            raise ValueError(f"case {case_id} maps to {len(values)} recordings")
        out[str(case_id)] = values[0]
    return out


def _default_boxes(root: Path) -> Dict[str, List[tuple]]:
    """Return ``frame_path -> [(x, y, w, h), ...]`` (pixels) from the SUN annotations."""

    import pandas as pd

    ann_path = root / "manifests" / "annotations.parquet"
    if not ann_path.exists():
        return {}
    ann = pd.read_parquet(ann_path)
    frames = pd.read_parquet(root / "manifests" / "frames.parquet", columns=["global_frame_id", "img_path"])
    path_of = dict(zip(frames["global_frame_id"], frames["img_path"]))
    boxes: Dict[str, List[tuple]] = {}
    for row in ann.itertuples(index=False):
        if getattr(row, "bbox_format", "xywh") != "xywh" or bool(getattr(row, "bbox_normalized", False)):
            raise ValueError("expected absolute xywh boxes")
        path = path_of.get(row.global_frame_id)
        if path is None:
            continue
        boxes.setdefault(Path(path).as_posix(), []).append(
            (float(row.bbox_x), float(row.bbox_y), float(row.bbox_w), float(row.bbox_h))
        )
    return boxes


def _assign_groups_exact(groups: List[tuple], k: int, per_fold: int) -> List[int] | None:
    """Assign ``groups`` (name, size) in the given order to ``k`` folds of exactly ``per_fold``.

    Depth-first search; at each step the folds are tried from the fewest assigned cases
    (ties by fold index). Returns the fold of each group or ``None`` when infeasible.
    """

    loads = [0] * k
    assign: List[int] = [-1] * len(groups)
    remaining = [0] * (len(groups) + 1)
    for i in range(len(groups) - 1, -1, -1):
        remaining[i] = remaining[i + 1] + groups[i][1]

    def rec(i: int) -> bool:
        if i == len(groups):
            return all(load == per_fold for load in loads)
        size = groups[i][1]
        for fold in sorted(range(k), key=lambda f: (loads[f], f)):
            if loads[fold] + size > per_fold:
                continue
            loads[fold] += size
            assign[i] = fold
            if sum(per_fold - load for load in loads) == remaining[i + 1] and rec(i + 1):
                return True
            loads[fold] -= size
            assign[i] = -1
        return False

    return assign if rec(0) else None


def build_sun_folds(
    sun_root: Path,
    out_dir: Path,
    partition_seed: int,
    frame_seed: int = 47,
    frames_per_case: int = 33,
    k: int = 5,
    *,
    negative_cap_frac: float = 0.6,
    indexer: Indexer | None = None,
    recordings: Dict[str, str] | None = None,
    boxes: Dict[str, List[tuple]] | None = None,
    verify: bool = True,
) -> Dict[str, Any]:
    """Build ``k`` recording-grouped cross-validation packs for one partition.

    * Positives: all cases, ``frames_per_case`` frames each selected with
      ``hmac_sha256(frame_path, frame_seed)`` (identical in every partition). Cases are
      grouped by recording; groups are shuffled with ``random.Random(partition_seed)`` and
      assigned to ``k`` folds of exactly ``n_pos / k`` cases, keeping each recording in one fold.
    * Negative videos: a video sharing the recording of a positive case goes to that case's
      fold; the remaining videos, grouped by recording, are shuffled with the partition seed
      and each is assigned in that order to the fold with the fewest negative frames so far.
    * Negative cases: per fold, ``n_pos / k`` non-overlapping contiguous chunks of
      ``frames_per_case`` frames from that fold's videos (``_allocate_negative_cases``, per-video
      cap ``negative_cap_frac`` of the fold target, chunk ranking seeded with the partition seed).
    * Pack ``f`` (written to ``<out_dir.parent>/<out_dir.name>_f<f>``): test = fold ``f``,
      val = fold ``(f + 1) % k``, train = the other folds.

    Returns the partition summary (also written to ``out_dir/partition.yaml``).
    """

    import random
    import yaml

    if indexer is None:
        indexer = _default_indexer
    index = indexer(sun_root)
    if recordings is None:
        recordings = _default_recordings(sun_root)
    if boxes is None:
        boxes = _default_boxes(sun_root)

    pos_cases = {cid: c for cid, c in index.items() if c.get("label") == 1}
    neg_cases = {cid: c for cid, c in index.items() if c.get("label") == 0}
    n_pos = len(pos_cases)
    if n_pos % k:
        raise ValueError(f"{n_pos} positive cases cannot be split into {k} equal folds")
    per_fold = n_pos // k

    rng = random.Random(partition_seed)
    pos_groups: Dict[str, List[str]] = {}
    for cid in sorted(pos_cases):
        pos_groups.setdefault(recordings[cid], []).append(cid)
    group_names = sorted(pos_groups)
    rng.shuffle(group_names)
    assignment = _assign_groups_exact([(g, len(pos_groups[g])) for g in group_names], k, per_fold)
    if assignment is None:
        raise AssertionError("no assignment of recordings to folds with equal positive counts")
    fold_of_recording = {g: f for g, f in zip(group_names, assignment)}
    pos_fold = {cid: fold_of_recording[recordings[cid]] for cid in pos_cases}

    # Negative videos
    neg_fold: Dict[str, int] = {}
    neg_frames = [0] * k
    free_groups: Dict[str, List[str]] = {}
    for cid in sorted(neg_cases):
        rec = recordings[cid]
        if rec in fold_of_recording:
            neg_fold[cid] = fold_of_recording[rec]
            neg_frames[neg_fold[cid]] += len(neg_cases[cid]["frames"])
        else:
            free_groups.setdefault(rec, []).append(cid)
    linked = sorted(neg_fold)
    free_names = sorted(free_groups)
    rng.shuffle(free_names)
    for rec in free_names:
        fold = min(range(k), key=lambda f: (neg_frames[f], f))
        for cid in free_groups[rec]:
            neg_fold[cid] = fold
            neg_frames[fold] += len(neg_cases[cid]["frames"])

    # Negative chunks per fold
    fold_neg_ids: Dict[int, List[str]] = {}
    fold_virtual: Dict[str, Dict[str, Any]] = {}
    for fold in range(k):
        cases_f = {cid: neg_cases[cid] for cid in neg_cases if neg_fold[cid] == fold}
        virtual, split_ids, _, _, _ = _allocate_negative_cases(
            cases_f,
            partition_seed,
            frames_per_case,
            targets={"train": per_fold, "val": 0, "test": 0},
            verify=verify,
            cap_frac=negative_cap_frac,
            min_sources=2,
        )
        if verify and len(split_ids["train"]) != per_fold:
            raise AssertionError(f"fold {fold}: {len(split_ids['train'])} negative cases")
        fold_neg_ids[fold] = sorted(split_ids["train"])
        fold_virtual.update(virtual)

    fold_pos_ids = {f: sorted(c for c in pos_cases if pos_fold[c] == f) for f in range(k)}

    def rows_for(case_ids: List[str], split: str) -> List[ManifestRow]:
        out: List[ManifestRow] = []
        for case_id in case_ids:
            case = pos_cases.get(case_id) or fold_virtual[case_id]
            source = case.get("source_case_id", case_id)
            frames = pick_k(case["frames"], frame_seed, frames_per_case, key=lambda r: r["frame_path"])
            for frame in frames:
                bxs = boxes.get(frame["frame_path"], []) if case["label"] == 1 else []
                out.append(
                    ManifestRow(
                        dataset="SUN",
                        split=split,
                        case_id=case_id,
                        frame_id=f"{case_id}/{frame['frame_path']}",
                        frame_path=frame["frame_path"],
                        label=case["label"],
                        store_id="sun",
                        morphology=frame.get("morphology", ""),
                        source_video=frame.get("source_video", ""),
                        frame_index=int(frame.get("frame_index", -1)),
                        width=int(frame.get("width", -1)),
                        height=int(frame.get("height", -1)),
                        synthetic_case_id=case.get("synthetic_case_id", ""),
                        source_case_id=source,
                        chunk_start=int(case.get("chunk_start", -1)),
                        chunk_end=int(case.get("chunk_end", -1)),
                        split_unit="case",
                        synthetic_case=bool(case.get("synthetic_case_id")),
                        recording_id=recordings[source],
                        polyp_bboxes=";".join(",".join(f"{v:g}" for v in b) for b in bxs),
                    )
                )
        return out

    git_commit = tool_provenance()["git_commit"]
    command = (
        f"polypdb sun folds --root {sun_root} --out {out_dir} --partition-seed {partition_seed} "
        f"--frame-seed {frame_seed} --frames-per-case {frames_per_case} --k {k}"
    )
    packs: Dict[str, Any] = {}
    for test_fold in range(k):
        val_fold = (test_fold + 1) % k
        train_folds = [f for f in range(k) if f not in (test_fold, val_fold)]
        membership = {
            "train": (sum((fold_pos_ids[f] for f in train_folds), []), sum((fold_neg_ids[f] for f in train_folds), [])),
            "val": (fold_pos_ids[val_fold], fold_neg_ids[val_fold]),
            "test": (fold_pos_ids[test_fold], fold_neg_ids[test_fold]),
        }
        splits = {s: rows_for(sorted(p) + sorted(n), s) for s, (p, n) in membership.items()}
        # The 70/15/15 targets of _compute_assertions do not apply to folds; check leakage,
        # balance and frames per case here.
        assertions = _compute_assertions(splits, frames_per_case, verify=False)
        assertions.pop("split_target_mismatches", None)
        counts = assertions["split_targets_met"]
        expected_pos = {"train": per_fold * (k - 2), "val": per_fold, "test": per_fold}
        if verify and (
            assertions["no_case_leakage_across_splits"] is not True
            or assertions["all_cases_have_33_frames"] is not True
            or any(counts[s]["pos_cases"] != expected_pos[s] or counts[s]["neg_cases"] != expected_pos[s] for s in counts)
        ):
            raise AssertionError(f"fold pack {test_fold}: split invariants not met: {counts}")
        recs = {s: {r.recording_id for r in rows} for s, rows in splits.items()}
        sources = {s: {r.source_case_id for r in rows if r.label == 0} for s, rows in splits.items()}
        for a, b in combinations(splits, 2):
            if verify and recs[a] & recs[b]:
                raise AssertionError(f"recording shared by {a} and {b}")
            if verify and sources[a] & sources[b]:
                raise AssertionError(f"negative source video shared by {a} and {b}")
        assertions.update(
            {
                "no_recording_leakage": True,
                "no_negative_source_video_leakage": True,
                "cases_per_fold": {"pos": per_fold, "neg": per_fold},
                "folds": {"train": train_folds, "val": val_fold, "test": test_fold},
            }
        )
        name = f"{out_dir.name}_f{test_fold}"
        meta = {
            "name": name,
            "version": "0.0",
            "generator": {
                "repo": "polyp-db-analysis",
                "git_commit": git_commit,
                "command": command,
                "partition_seed": partition_seed,
                "frame_seed": frame_seed,
            },
            "policy": {
                "unit_of_split": "recording",
                "recording_rule": "timestamp and recording id of source_frame_id (one colonoscopy)",
                "k": k,
                "val_fold": "(test_fold + 1) % k",
                "frames_per_case": frames_per_case,
                "positive_assignment": "recordings shuffled with random.Random(partition_seed); exact equal folds",
                "negative_video_assignment": "linked to positive recording, else shuffled order to fold with fewest negative frames",
                "negative_chunk_cap_fraction": negative_cap_frac,
                "chunk_ranking": "hmac_sha256(case_id/chunk, partition_seed)",
            },
            "frame_sampling": {
                "selection": "hmac_sha256(frame_path,salt)",
                "path_is_relative_to": "roots.sun",
                "salt_id": f"seed-{frame_seed}",
                "frames_per_case": frames_per_case,
            },
            "roots": {"sun": str(sun_root)},
            "assertions": assertions,
            "splits": {
                s: {
                    "pos_cases": sorted(p),
                    "neg_cases": sorted(n),
                    "neg_source_videos": sorted({fold_virtual[c]["source_case_id"] for c in n}),
                    "recordings": sorted(recs[s]),
                }
                for s, (p, n) in membership.items()
            },
        }
        pack_dir = out_dir.parent / name
        write_pack(pack_dir, splits, meta)
        packs[name] = str(pack_dir)

    summary = {
        "partition": out_dir.name,
        "partition_seed": partition_seed,
        "frame_seed": frame_seed,
        "k": k,
        "folds": {
            f: {
                "pos_cases": fold_pos_ids[f],
                "neg_videos": sorted(c for c in neg_cases if neg_fold[c] == f),
                "neg_cases": fold_neg_ids[f],
                "neg_frames_available": neg_frames[f],
            }
            for f in range(k)
        },
        "linked_negative_videos": linked,
        "packs": packs,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "partition.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
    return summary


def negative_video_partition(summary: Dict[str, Any]) -> frozenset:
    """Negative-video assignment of a partition as a set of per-fold sets (label-free)."""

    return frozenset(frozenset(v["neg_videos"]) for v in summary["folds"].values())
