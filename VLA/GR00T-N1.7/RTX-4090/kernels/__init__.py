from blocks import Blocks

def make(m,a,step,variant):
    if variant=='base':return Blocks(m,a,step,variant)
    from .candidate import Optimized
    return Optimized(m,a,step,variant)
