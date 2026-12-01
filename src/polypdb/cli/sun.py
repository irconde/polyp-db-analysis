"""CLI utilities for SUN dataset operations."""

from pathlib import Path
import yaml

from ..datasets.sun_build import build_sun_folds, build_sun_full, build_sun_morphology
from ..datasets.sun_corrupt import build_sun_corrupt
from ..datasets.sun_perturbations import build_sun_cv_perturbations, build_sun_test_perturbations
from ..datasets.phase3_perturbations import build_external_perturbations, build_sun_phase3_perturbations
from ..subsets.sun_subsets import (
    CANONICAL_SUBSET_PERCENTAGES,
    CANONICAL_SUBSET_SEED,
    build_sun_canonical_subsets,
    build_sun_train_subsets,
)

def register(subparsers) -> None:
    parser = subparsers.add_parser("sun", help="SUN dataset utilities")
    sub = parser.add_subparsers(dest="sun_command", required=True)

    build = sub.add_parser("build", help="Build SUN full manifest pack")
    build.add_argument("--root", type=Path, required=True, help="Path to SUN dataset root")
    build.add_argument("--out", type=Path, required=True, help="Output directory")
    build.add_argument("--seed", type=int, required=True, help="Selection seed")
    build.add_argument(
        "--frames-per-case",
        type=int,
        default=33,
        help="Frames to retain per case (default: 33)",
    )
    build.set_defaults(func=_run_build)

    morph = sub.add_parser(
        "morph", help="Build SUN morphology-stratified manifest pack"
    )
    morph.add_argument("--root", type=Path, required=True, help="Path to SUN dataset root")
    morph.add_argument("--out", type=Path, required=True, help="Output directory")
    morph.add_argument("--seed", type=int, required=True, help="Selection seed")
    morph.add_argument(
        "--frames-per-case",
        type=int,
        default=33,
        help="Frames to retain per case (default: 33)",
    )
    morph.set_defaults(func=_run_morph)

    subsets = sub.add_parser("subsets", help="Create SUN train subset packs")
    subsets.add_argument("--pack", type=Path, required=True, help="Path to sun_full pack")
    subsets.add_argument("--percents", type=int, nargs="+", required=True, help="Percents of cases per class to retain")
    subsets.add_argument("--seeds", type=int, nargs="+", required=True, help="Selection seeds")
    subsets.add_argument("--out", type=Path, required=True, help="Output directory")
    subsets.set_defaults(func=_run_subsets)

    canonical = sub.add_parser(
        "subsets-canonical", help="Create canonical SUN train subset packs"
    )
    canonical.add_argument("--pack", type=Path, required=True, help="Path to sun_full pack")
    canonical.add_argument(
        "--percents",
        type=int,
        nargs="+",
        default=list(CANONICAL_SUBSET_PERCENTAGES),
        help="Subset percentages (default: canonical 5 10 25 50 100)",
    )
    canonical.add_argument(
        "--seed",
        type=int,
        default=CANONICAL_SUBSET_SEED,
        help="Canonical selection seed (default: 13)",
    )
    canonical.add_argument("--out", type=Path, required=True, help="Output directory")
    canonical.set_defaults(func=_run_subsets_canonical)

    corrupt = sub.add_parser("corrupt", help="Create corrupted SUN pack")
    corrupt.add_argument("--pack", type=Path, required=True, help="Path to sun_full pack")
    corrupt.add_argument("--out", type=Path, required=True, help="Output directory")
    corrupt.add_argument(
        "--variant",
        type=str,
        default="corrupt",
        help="Variant label for corrupted frames (default: corrupt)",
    )
    corrupt.set_defaults(func=_run_corrupt)

    perturb = sub.add_parser("perturb", help="Create SUN test perturbation pack")
    perturb.add_argument(
        "--pack", type=Path, required=True, help="Path to sun_full pack"
    )
    perturb.add_argument("--out", type=Path, required=True, help="Output directory")
    perturb.add_argument(
        "--rng-master-seed",
        type=int,
        default=47,
        help="Master seed for perturbation RNGs (default: 47)",
    )
    perturb.add_argument(
        "--occlusion-avoid",
        action="store_true",
        help="Precompute occlusion rectangles and polyp coverage, and add the occlusion_avoid conditions",
    )
    perturb.add_argument("--image-size", type=int, default=224, help="Resized frame size for occlusion geometry")
    perturb.set_defaults(func=_run_perturb)

    p3 = sub.add_parser("perturb3", help="Phase 3 perturbation pack of one cross-validation cell")
    p3.add_argument("--phase2-pack", type=Path, required=True, help="Phase 2 perturbation pack of the cell")
    p3.add_argument("--fold-pack", type=Path, required=True, help="Fold pack of the cell (donor frames from train)")
    p3.add_argument("--out", type=Path, required=True)
    p3.add_argument("--rng-master-seed", type=int, default=47)
    p3.set_defaults(func=lambda a: _print_pack(build_sun_phase3_perturbations(a.phase2_pack, a.fold_pack, a.out, a.rng_master_seed), a.out))

    ext = sub.add_parser("external-perturb3", help="Phase 3 conditions on an external test pack (e.g. PolypGen)")
    ext.add_argument("--pack", type=Path, required=True)
    ext.add_argument("--out", type=Path, required=True)
    ext.add_argument("--rng-master-seed", type=int, default=47)
    ext.set_defaults(func=lambda a: _print_pack(build_external_perturbations(a.pack, a.out, a.rng_master_seed), a.out))

    folds = sub.add_parser("folds", help="Build recording-grouped k-fold packs for one partition")
    folds.add_argument("--root", type=Path, required=True, help="Path to SUN dataset root")
    folds.add_argument("--out", type=Path, required=True, help="Partition directory; packs are written next to it as <out>_f<k>")
    folds.add_argument("--partition-seed", type=int, required=True)
    folds.add_argument("--frame-seed", type=int, default=47)
    folds.add_argument("--frames-per-case", type=int, default=33)
    folds.add_argument("--k", type=int, default=5)
    folds.add_argument("--negative-cap-frac", type=float, default=0.6)
    folds.set_defaults(func=_run_folds)



def _run_build(args) -> None:
    build_sun_full(
        args.root,
        args.out,
        args.seed,
        frames_per_case=args.frames_per_case,
    )
    manifest = yaml.safe_load((args.out / "manifest.yaml").read_text(encoding="utf-8"))
    print(args.out)
    print(manifest.get("counts", {}))



def _run_subsets(args) -> None:
    build_sun_train_subsets(args.pack, args.percents, args.seeds, args.out)
    include_seed = len(set(args.seeds)) > 1
    for percent in args.percents:
        for seed in args.seeds:
            suffix = f"_seed{seed}" if include_seed else ""
            pack_dir = args.out / f"sun_p{percent:02d}{suffix}"
            manifest = yaml.safe_load(
                (pack_dir / "manifest.yaml").read_text(encoding="utf-8")
            )
            print(pack_dir)
            print(manifest.get("counts", {}))


def _run_subsets_canonical(args) -> None:
    percents = tuple(sorted(set(args.percents)))
    build_sun_canonical_subsets(args.pack, args.out, seed=args.seed, percents=percents)
    for percent in percents:
        pack_dir = args.out / f"sun_p{percent:02d}"
        manifest = yaml.safe_load(
            (pack_dir / "manifest.yaml").read_text(encoding="utf-8")
        )
        print(pack_dir)
        print(manifest.get("counts", {}))


def _run_corrupt(args) -> None:
    build_sun_corrupt(args.pack, args.out, variant=args.variant)
    manifest = yaml.safe_load((args.out / "manifest.yaml").read_text(encoding="utf-8"))
    print(args.out)
    print(manifest.get("counts", {}))


def _run_folds(args) -> None:
    summary = build_sun_folds(
        args.root,
        args.out,
        args.partition_seed,
        frame_seed=args.frame_seed,
        frames_per_case=args.frames_per_case,
        k=args.k,
        negative_cap_frac=args.negative_cap_frac,
    )
    for name, path in summary["packs"].items():
        print(name, path)


def _print_pack(meta, out) -> None:
    print(out)
    print(meta.get("assertions", {}).get("per_condition_row_count", {}))


def _run_perturb(args) -> None:
    if args.occlusion_avoid:
        build_sun_cv_perturbations(
            args.pack, args.out, rng_master_seed=args.rng_master_seed, image_size=args.image_size
        )
    else:
        build_sun_test_perturbations(
            args.pack, args.out, rng_master_seed=args.rng_master_seed
        )
    manifest = yaml.safe_load((args.out / "manifest.yaml").read_text(encoding="utf-8"))
    print(args.out)
    print(manifest.get("counts", {}))


def _run_morph(args) -> None:
    build_sun_morphology(
        args.root,
        args.out,
        args.seed,
        frames_per_case=args.frames_per_case,
    )
    manifest = yaml.safe_load((args.out / "manifest.yaml").read_text(encoding="utf-8"))
    print(args.out)
    print(manifest.get("counts", {}))

__all__ = ["register"]
