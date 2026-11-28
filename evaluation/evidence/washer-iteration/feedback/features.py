import numpy as np


def features(uv, reset_uv, prior, state, step):
    q=state[:6]
    # The camera encoder can estimate a fresh correction to the reset source/seat prior.
    return np.r_[(uv.reshape(-1)-np.tile([48,27],6))/35,
                 (reset_uv.reshape(-1)-np.tile([48,27],6))/35,
                 (uv-reset_uv).reshape(-1)/35,
                 np.sin(q),np.cos(q),state[6],state[7:]*3,
                 (prior-[.61,-.38,.61,.09])*6,min(step/300.,3.)].astype('float32')
