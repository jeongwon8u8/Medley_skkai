# Dataset card

210 eligible PD participants form the main cohort (110 PD-EEG, 100 Iowa). Inputs are directly stored COMMON_20 eyes-open resting EEG and age/sex, with MoCA total as the regression target. EEG caches contain float32 [windows,20,1000] and matching sample offsets and amplitude flags. Processing uses common-20 CAR, 0.3–45 Hz filtering, anti-aliased 200 Hz resampling, 5-second nonoverlapping windows, tail dropped, and fixed nominal µV/100 scaling. Flags do not reject windows. The policy and ordered channels are versioned in config/.

The Iowa release's physical unit is unidentified. Its nominal µV interpretation is Convention-supported by EEGLAB convention, MNE behavior and matching numerical replays, and was accepted for this study. Local randomly initialized CBraMod accepted real 20/17/7-channel inputs. Strict loading and forward/backward with official pretrained weights remain unverified. Colab and RunPod were not executed. Cross-cohort duplicate people remain unverified because there is no common person-level crosswalk. BrainLat remains an external candidate and is outside this release. PD-EEG acknowledgement metadata requests author contact, which is pending.

The approved packages, private manifests and split IDs are distributed separately. The repository contains configurations, code and aggregates.
