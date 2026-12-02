"""Load the original EEGLAB header and memory-map an EEG as epochs × channels × samples."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.io import loadmat

def load_subject(root, uid):
    root = Path(root)
    with (root / "test_subjects.csv").open() as f:
        subjects = {r["subject_uid"]: r for r in csv.DictReader(f)}
    row = subjects[uid]
    header = root / row["set_path"]
    mat = loadmat(header, simplify_cells=True)
    eeg = mat.get("EEG", mat)
    signal = header.with_name(str(eeg["data"]))
    assert signal == root / row["fdt_path"]
    channels, samples, epochs = (int(eeg[k]) for k in ("nbchan", "pnts", "trials"))
    assert signal.stat().st_size == channels * samples * epochs * 4
    waveform = np.memmap(signal, dtype="<f4", mode="r", shape=(epochs, samples, channels))
    labels = [ch["labels"] for ch in eeg["chanlocs"]]
    return row, waveform.transpose(0, 2, 1), labels

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("uid", nargs="?", default="brainlat:AR:sub-40001")
    args = parser.parse_args()
    row, eeg, labels = load_subject(args.root, args.uid)
    print(row["subject_uid"], eeg.shape, row["sampling_hz"], labels[:5])
