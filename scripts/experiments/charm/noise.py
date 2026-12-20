"""Control: 20 columns of label-free random noise, to see how far MRR moves from extra columns alone."""
import numpy as np
from charm_common import save_block
rng = np.random.default_rng(0)
save_block("noise", rng.random((4353487, 20), dtype=np.float32), [f"noise{i}" for i in range(20)])
