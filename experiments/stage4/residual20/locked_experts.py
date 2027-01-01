"""Do not reselect. All five E20 winners disabled confidence, so also switch it on."""
import experts
original=experts.profiles
def paired(i,tag):
    variants=original(i,tag)
    assert variants['locked']['confidence']==0
    variants['withConfidence']=dict(variants['locked'],confidence=.5)
    return variants
experts.profiles=paired
experts.main('G20')
