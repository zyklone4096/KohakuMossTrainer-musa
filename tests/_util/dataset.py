"""A small kohya-layout slice of the KOHAKUMOSS_DATASET dataset and its DATASETS
entry, for the real-weights tests."""

import shutil
from pathlib import Path

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")


def kohya_slice(src: Path, dst: Path, n: int) -> Path:
    """At most `n` images with sidecars from the first two image folders, or root
    images in a `1_data` folder; subfolder names are preserved."""
    folders = sorted(
        p
        for p in src.iterdir()
        if p.is_dir() and any(f.suffix.lower() in IMAGE_SUFFIXES for f in p.iterdir())
    )[:2]
    if not folders and any(p.suffix.lower() in IMAGE_SUFFIXES for p in src.iterdir()):
        folders = [src]
    if n <= 0 or not folders:
        raise ValueError("dataset slice needs images and a positive sample count")
    for i, folder in enumerate(folders):
        out = dst / ("1_data" if folder == src else folder.name)
        out.mkdir(parents=True)
        images = sorted(
            f for f in folder.iterdir() if f.suffix.lower() in IMAGE_SUFFIXES
        )
        for image in images[: n // len(folders) + (i < n % len(folders))]:
            for sidecar in folder.glob(image.stem + ".*"):
                if sidecar.suffix.lower() in (*IMAGE_SUFFIXES, ".txt", ".json"):
                    shutil.copy2(sidecar, out / sidecar.name)
    return dst


def kohya_source(path: Path) -> dict:
    """The DATASETS entry of a slice (kohya source, artist from the folder name)."""
    return {
        "source": "kohya",
        "path": str(path),
        "repeat_prefix": "first",
        "artist_from_folder": "name",
        "txt_as": "tags",
    }
