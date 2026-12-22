"""Reference for components.md: scipy.ndimage.label with face
connectivity, then each component renumbered to its smallest raveled
position, which is what label propagation converges to."""
import numpy as np
from scipy import ndimage

bg = 1e9


def components(fg):
    lab, n = ndimage.label(fg)
    out = np.full(fg.shape, bg)
    ids = np.arange(fg.size).reshape(fg.shape)
    for k in range(1, n + 1):
        out[lab == k] = ids[lab == k].min()
    return out



# ---------------------------------------------------------------- tests
def CASES(r):
    return {"components": (r.random((4, 5, 3)) > 0.55,)}
