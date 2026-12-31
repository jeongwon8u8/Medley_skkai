import tempfile
import numpy as np
import features
from threadpoolctl import threadpool_limits

with tempfile.TemporaryDirectory() as t, threadpool_limits(limits=1):
    r = np.random.default_rng(7).standard_normal
    path = t + "/x.npz"
    np.savez(
        path,
        uid=np.arange(210),
        role=[np.roll([0] * 134 + [1] * 34 + [2] * 42, 42 * i) for i in range(5)],
        clinical=r((5, 210, 4)),
        lead=r((210, 20, 128)),
        spectral=r((210, 1)),
        anchor=r((5, 210)),
        hidden=r((5, 210, 8)),
        cohort=np.repeat(["pd", "iowa"], 105),
        y=r(210),
    )
    features.run(path, t + "/out")
    assert len(features.pd.read_csv(t + "/out/probes.csv")) == 141
