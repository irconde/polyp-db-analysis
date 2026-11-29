"""Recording-grouped k-fold packs and their perturbation packs (real SUN data).

Set ``SUN_ROOT`` to a canonical SUN dataset root (``images/`` and ``manifests/``) and
``SUN_FULL_PACK`` to the ``sun_full`` pack; the tests are skipped otherwise.
"""

import os
from pathlib import Path

import pytest

from polypdb.datasets.sun_build import build_sun_folds, negative_video_partition
from polypdb.datasets.sun_perturbations import build_sun_cv_perturbations
from polypdb.manifests.io import read_csv

SUN_ROOT = os.environ.get("SUN_ROOT")
SUN_FULL_PACK = os.environ.get("SUN_FULL_PACK")
pytestmark = pytest.mark.skipif(not SUN_ROOT, reason="SUN_ROOT not set")

PARTITIONS = {0: 47, 1: 29, 2: 13}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    base = tmp_path_factory.mktemp("folds")
    out = {}
    for r, seed in PARTITIONS.items():
        summary = build_sun_folds(Path(SUN_ROOT), base / f"sun_cv5_r{r}", seed)
        out[r] = (summary, base)
    return out


def _load(base, r, f, split):
    return read_csv(base / f"sun_cv5_r{r}_f{f}" / f"{split}.csv")


def test_partition_sizes_and_test_folds(built):
    for r, (summary, base) in built.items():
        cases, frames, seen_in_test = set(), 0, []
        for f in range(5):
            rows = sum((_load(base, r, f, s) for s in ("train", "val", "test")), [])
            assert len({x.case_id for x in rows}) == 200
            assert len(rows) == 6600
            seen_in_test.extend({x.case_id for x in _load(base, r, f, "test")})
        assert len(seen_in_test) == 200 and len(set(seen_in_test)) == 200


def test_positive_frames_equal_sun_full(built):
    if not SUN_FULL_PACK:
        pytest.skip("SUN_FULL_PACK not set")
    full = set()
    for split in ("train", "val", "test"):
        full |= {x.frame_path for x in read_csv(Path(SUN_FULL_PACK) / f"{split}.csv") if x.label == 1}
    for r, (_, base) in built.items():
        pos = set()
        for split in ("train", "val", "test"):
            pos |= {x.frame_path for x in _load(base, r, 0, split) if x.label == 1}
        assert pos == full


def test_no_recording_or_video_leakage_and_balance(built):
    for r, (_, base) in built.items():
        for f in range(5):
            splits = {s: _load(base, r, f, s) for s in ("train", "val", "test")}
            for a in splits:
                rows = splits[a]
                assert sum(x.label for x in rows) * 2 == len(rows)
                for b in splits:
                    if a < b:
                        assert not ({x.recording_id for x in rows} & {x.recording_id for x in splits[b]})
                        neg_a = {x.source_case_id for x in rows if x.label == 0}
                        neg_b = {x.source_case_id for x in splits[b] if x.label == 0}
                        assert not (neg_a & neg_b)


def test_partitions_differ(built):
    parts = [negative_video_partition(built[r][0]) for r in PARTITIONS]
    assert len(set(parts)) == len(parts)
    pos = [frozenset(frozenset(v["pos_cases"]) for v in built[r][0]["folds"].values()) for r in PARTITIONS]
    assert len(set(pos)) == len(pos)


def test_occlusion_avoid_has_zero_coverage(built, tmp_path):
    _, base = built[0]
    build_sun_cv_perturbations(base / "sun_cv5_r0_f0", tmp_path / "perturb", 47)
    rows = read_csv(tmp_path / "perturb" / "test.csv")
    avoid = [x for x in rows if x.perturbation_id.startswith("occ_avoid") and x.label == 1]
    assert avoid and all(float(x.polyp_coverage) == 0.0 for x in avoid)
    occ = [x for x in rows if x.perturbation_id.startswith("occ_a") and x.label == 1]
    assert occ and all(x.polyp_coverage != "" for x in occ)
