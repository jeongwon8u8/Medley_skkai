# BrainLat PD external MoCA evaluation

14 patients (7 Argentina, 7 Chile), one row per patient. Use for held-out evaluation. The MoCA total is the regression target. Age and sex are the C0 inputs. Do not use the target, patient ID or file names as predictors. Aggregate epoch predictions per patient before scoring.

## Quick start

Extract BrainLat_PD_MoCA14.zip and run from its root:

    python -m pip install numpy scipy
    python load_subject.py . brainlat:CL:sub-40015

The returned array is epochs × original channels × samples, in the native EEGLAB file units. All recordings are 512 Hz. CL/sub-40021 is continuous (one trial), AR/sub-40013 has 127 channels. The others have 128 channels. The training cohort’s 20-channel mapping and model-specific preprocessing must be applied separately. Keep BrainLat out of encoder development; BrainLat-trained LEAD does not provide an independent external test here.

## Files

- test_subjects.csv — participant key, demographics, MoCA, relative SET/FDT paths, dimensions and sample rate.
- EEG/AR and EEG/CL — original headers and unmodified signal bytes. FDT names match the internal SET references.
- eligibility_29.csv — available-input audit at assembly time for the 29 PD candidates.
- source_files.csv — Synapse file IDs, local relative paths and SHA-256 hashes for all 28 files.
- load_subject.py — minimal read-only loader.
- download.py — reconstruct the same EEG tree using your own Synapse login.

## Source

Prado et al., Scientific Data 10, 889 (2023), https://doi.org/10.1038/s41597-023-02806-8. Original BrainLat EEG dataset and CC0 statement: https://www.synapse.org/Synapse:syn51549340/wiki/624187.

AR/sub-40013 has an empty chanlocs field. Its 127 signal traces are readable, but the channel order needs independent verification before use in a channel-specific model. The loader returns an empty labels list for this patient.

To reconstruct from GitHub, use Python 3.11+, install synapseclient, numpy and scipy, set SYNAPSE_AUTH_TOKEN for your own Synapse account and run python download.py from this folder. The SHA-256 check validates all 28 files against the assembled release.
