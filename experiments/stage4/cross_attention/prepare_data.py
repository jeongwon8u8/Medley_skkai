"""Verify the two team archives and stage only the approved C0 study inputs."""

import argparse
import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from run_fold import load_study

INPUTS = {
    "compare.zip": (
        "6672a773e583338edd0f4f7d583bd2327816b7764acc6f902d68729220795b44",
        ("frozen/lead_leapd_7/features_all.npz", "frozen/lead_common_20/features_all.npz"),
    ),
    "Clinical_Dataset.zip": (
        "6775c88610e4156591b3eb719f39f59378cd16a14ddb84b1637befbabd24377d",
        ("clinical/clinical_features.csv", "labels/targets.csv", "splits/fold_assignments.csv"),
    ),
}
CACHE7, CACHE20 = INPUTS["compare.zip"][1]


def verify(archive, expected):
    digest = hashlib.sha256()
    with archive.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 differs from the team manifest: {archive.name}")


def extract(archive, members, target):
    with ZipFile(archive) as source:
        for member in members:
            matches = [name for name in source.namelist()
                       if name == member or name.endswith("/" + member)]
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one {member} in {archive.name}")
            output = target / member
            output.parent.mkdir(parents=True, exist_ok=True)
            with source.open(matches[0]) as incoming, output.open("xb") as outgoing:
                shutil.copyfileobj(incoming, outgoing)


def validate(target):
    eeg, _, labels, folds, _ = load_study(target, target / CACHE7, target / CACHE20)
    print(f"Validated {len(labels)} UIDs, folds {sorted(folds)}, "
          f"7ch {eeg[7].shape}, 20ch {eeg[20].shape}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path, default=Path("/workspace/private"))
    args = parser.parse_args()
    private = args.private.resolve(strict=True)
    repository = Path(__file__).resolve().parents[3]
    if private.is_relative_to(repository):
        parser.error("The private data directory must be outside the Git checkout")
    for name, (digest, _) in INPUTS.items():
        verify(private / name, digest)
    target = private / "verified_c0"
    if target.exists():
        parser.error("verified_c0 already exists. Preserve it and choose a fresh staging directory.")
    with TemporaryDirectory(prefix=".c0-stage-", dir=private) as temp:
        staging = Path(temp) / "verified_c0"
        for name, (_, members) in INPUTS.items():
            extract(private / name, members, staging)
        validate(staging)
        staging.rename(target)
    print(f"Verified study inputs staged under {target}")


if __name__ == "__main__":
    main()
