"""Verify the BrainLat external package by content, without exporting identifiers."""

import hashlib
import io
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.io import loadmat
from study import require

# isort: split
from run_fold import CHANNELS


def run(root, out):
    subjects = pd.read_csv(root / "test_subjects.csv").set_index(
        "subject_uid", verify_integrity=True
    )
    files = pd.read_csv(root / "source_files.csv").set_index(
        "sha256", verify_integrity=True
    )
    require(len(files) == 28 and len(subjects) == 14, "External manifest")
    seen = {}
    headers = {}
    for archive in sorted((root / "brain").glob("*.zip")):
        with ZipFile(archive) as z:
            for item in z.infolist():
                if not item.filename.lower().endswith((".fdt", ".set")):
                    continue
                with z.open(item) as stream:
                    h = hashlib.file_digest(stream, "sha256").hexdigest()
                if h not in files.index:
                    continue
                path = files.loc[h, "path"]
                seen[path] = item.file_size
                if path.endswith(".set"):
                    d = loadmat(io.BytesIO(z.read(item)), simplify_cells=True)
                    headers[path] = d.get("EEG", d)
    require(set(seen) == set(files.path), "Missing or corrupted SET/FDT")
    records = []
    for uid, r in subjects.iterrows():
        d = headers[r.set_path]
        count = int(d["nbchan"])
        require(
            (count, d["srate"], d["pnts"], d["trials"])
            == (r.channels, r.sampling_hz, r.points_per_epoch, r.epochs),
            "Header",
        )
        require(
            seen[r.fdt_path] == count * r.points_per_epoch * r.epochs * 4,
            "Signal shape",
        )
        loc = d.get("chanlocs", [])
        names = [str(v["labels"]).upper() for v in loc]
        coords = sum(
            all(
                np.asarray(v.get(k, [])).size == 1 and np.isfinite(float(v[k]))
                for k in "XYZ"
            )
            for v in loc
        )
        direct = {
            f"match{ch}": len(set(map(str.upper, chs)).intersection(names))
            for ch, chs in CHANNELS.items()
        }
        records.append(
            dict(
                country=uid.split(":")[1],
                channels=count,
                sampling=int(d["srate"]),
                continuous=r.epochs == 1,
                labels=len(names),
                coordinates=coords,
                **direct,
            )
        )
    agg = pd.DataFrame(records).value_counts().reset_index(name="n")
    print(agg.to_string(index=False))
    agg.to_csv(out, index=False, mode="x")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
