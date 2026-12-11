"""Build motor features from training-fold statistics only."""
import pandas as pd


def motor_features(data, train, options):
    if options not in ([], ["--shared-motor"]):
        raise ValueError("Expected optional --shared-motor")
    x = pd.DataFrame(index=data.index)
    x["age"] = (data.age - train.age.mean()) / train.age.std(ddof=0)
    x["sex"] = data.sex
    x["cohort"] = (data.cohort == "iowa").astype(float)
    if options:
        x["motor"] = (data.motor - train.motor.mean()) / train.motor.std(ddof=0)
    else:
        for cohort in ("pd_eeg", "iowa"):
            values = train.loc[train.cohort == cohort, "motor"]
            scaled = (data.motor - values.mean()) / values.std(ddof=0)
            x[cohort + "_motor"] = scaled.where(data.cohort == cohort, 0.)
    return x
