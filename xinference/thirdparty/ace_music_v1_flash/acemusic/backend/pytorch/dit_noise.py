"""Match MLX's float32 DiT noise using the Threefry2x32-20 counter algorithm.

Reference: mlx v0.32.5, mlx/random.cpp (uniform and normal) and
mlx/backend/cpu/threefry.cpp. PyTorch supplies the inverse error function.
"""

import numpy as np
import torch


def seeded_noise(frames, seed):
    """Apply Threefry2x32 to MLX's split counter, then its uniform-to-normal transform."""
    # DiT latents have 128 channels, so the two counter halves are equally sized.
    half = frames * 128 // 2
    key_hi = (seed >> 32) & 0xFFFFFFFF
    key_lo = seed & 0xFFFFFFFF
    keys = (key_hi, key_lo, key_hi ^ key_lo ^ 0x1BD11BDA)
    left = np.arange(half, dtype=np.uint32) + np.uint32(key_hi)
    right = np.arange(half, 2 * half, dtype=np.uint32) + np.uint32(key_lo)
    rotations = ((13, 15, 26, 6), (17, 29, 16, 24))
    for block in range(5):
        for shift in rotations[block % 2]:
            left += right
            right = left ^ ((right << shift) | (right >> (32 - shift)))
        left += np.uint32(keys[(block + 1) % 3])
        right += np.uint32((keys[(block + 2) % 3] + block + 1) & 0xFFFFFFFF)

    # These rounded endpoints match mlx.random.normal with a float32 output.
    uniform = np.concatenate((left, right)).astype(np.float32) * np.float32(2.0**-32)
    upper = np.nextafter(np.float32(1.0), np.float32(0.0))
    np.minimum(uniform, upper, out=uniform)
    uniform *= 2
    uniform -= upper
    normal = torch.from_numpy(uniform).erfinv_().mul_(2**0.5)
    return normal.reshape(frames, 128)
