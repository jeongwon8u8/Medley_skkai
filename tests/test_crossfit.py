import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments/stage4/cross_attention"))
from clinical_crossfit import inner_folds
from data import standardize

def test_inner_isolation_and_train_only_scaling():
    tr=np.arange(134)
    groups=np.array([0]*71+[1]*63+[0]*76)
    splits=list(inner_folds(tr,groups))
    assert len(splits)==4
    np.testing.assert_array_equal(np.sort(np.concatenate([b for _,b in splits])),tr)
    for fit,hold in splits:
        assert not set(fit)&set(hold)
        assert set(fit)|set(hold)==set(tr)
        assert set(fit).isdisjoint(range(134,210))
        assert abs(groups[hold].mean()-groups[tr].mean())<.04
    x=np.arange(210,dtype=float)[:,None]
    _,a=standardize(x,tr)
    x[134:]+=1e6
    _,b=standardize(x,tr)
    assert a==b
