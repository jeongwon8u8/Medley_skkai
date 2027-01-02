"""Load pinned baseline implementations and verify v3 input bytes locally."""

import hashlib
import io
import json
import subprocess
import sys
import zipfile

from model.data import P, work

directory = work / "reference"
directory.mkdir(exist_ok=True)
root = work / "raw" / "EEG_Dataset"


def setup():
    pkg = json.loads((P / "PACKAGE_MANIFEST_v3.json").read_text())["archives"][
        "EEG_Dataset_v3.zip"
    ]
    raw = b"".join(p.read_bytes() for p in sorted(P.glob("EEG_Dataset_v3.zip.???")))
    assert hashlib.sha256(raw).hexdigest() == pkg["sha256"]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for k, digest in pkg["files_sha256"].items():
            if not k.endswith((".npz", ".json", ".csv")):
                continue
            p = root.parent / k
            assert p.resolve().is_relative_to(root.resolve())
            if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == digest:
                continue
            b = z.read(k)
            assert hashlib.sha256(b).hexdigest() == digest
            p.parent.mkdir(exist_ok=True, parents=True)
            p.write_bytes(b)


def modules():
    import importlib

    sys.path.insert(0, str(directory))
    channels = json.loads(
        (root / "config/channel_config.json").read_text(encoding="utf-8-sig")
    )["common_20"]
    assert len(channels) == 20
    for name in ["b1_leapd", "b1_leapd_v2", "b2_spectral", "b3_eegnet", "b4_ceednet"]:
        code = subprocess.check_output(
            ["git", "show", f"6bf61ba:experiments/evaluation_baselines/{name}.py"]
        )
        (directory / (name + ".py")).write_bytes(code)
        m = importlib.import_module(name)
        m.LEAPD_7 = channels
        m.CHANNELS = "common_20"
        m.N_CH = 20
        yield m


if __name__ == "__main__":
    setup()
    a, b, c, _, _ = modules()
    print("verified", flush=True)
    c.extract_all(root, directory / "spectral.csv")
    a.load_lpc(root, directory)
    b.autocorr(root, directory, b.BANDS)
