"""Do not reselect. Include the confidence intervention for the matched comparison."""
import experts
original=experts.profiles
def paired(i,tag):
    variants=original(i,tag)

    variants['withConfidence']=dict(variants['locked'],confidence=.5)
    return variants
experts.profiles=paired
experts.main('G07')

