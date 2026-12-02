"""Run from this folder: pip install synapseclient ; set SYNAPSE_AUTH_TOKEN ; python download.py"""
import csv
import hashlib
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import synapseclient

root = Path(__file__).resolve().parent
syn = synapseclient.Synapse()
syn.login(authToken=os.environ["SYNAPSE_AUTH_TOKEN"])
with (root / "source_files.csv").open() as f:
    for row in csv.DictReader(f):
        dest = root / row["path"]
        def matches(path):
            with path.open("rb") as stream:
                return hashlib.file_digest(stream, "sha256").hexdigest() == row["sha256"]
        if dest.exists() and matches(dest):
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            src = Path(syn.get(row["synapse_id"], downloadLocation=tmp).path)
            if not matches(src):
                raise ValueError(f"Source bytes changed for {row['synapse_id']}")
            shutil.move(str(src), dest)
