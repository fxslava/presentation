"""Run with py probe_e8.py C:/ascend-moe-engine/tests/research."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
from extreme_niah_benchmark import _encode_batch, _decode_batch, TurboLatticeQuantizer

codec = TurboLatticeQuantizer.for_standard_normal(2, "e8", group_size=32)
x = np.ones((2, 512), dtype=np.float32)
x[0, :2], x[1, :2] = (3, 1.5), (1.5, 3)
packet = _encode_batch(x, codec, 512)
assert np.array_equal(*packet.scales_f32)
assert np.array_equal(*packet.lloyd_indices_packed)
assert packet.lattice_codewords_i16.shape == x.shape
np.testing.assert_array_equal(packet.lattice_codewords_i16[:, :2], [[4, 0], [0, 4]])
decoded = _decode_batch(packet, codec)
np.testing.assert_allclose(decoded[:, :2], [[2.915675, 1.714882], [1.714882, 2.915675]], atol=1e-6)
print("Identical scales and indices. Distinct reconstructed pairs:", decoded[:, :2])
