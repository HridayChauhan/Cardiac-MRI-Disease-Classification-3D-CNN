"""Smoke checks with synthetic data only. Run from the repository root."""
import numpy as np
from cardiac.mri.preprocess import resize_volume, zscore

x = np.arange(600, dtype=float).reshape(10, 10, 6)
v = zscore(resize_volume(x))
assert v.shape == (128, 128, 8)
assert abs(v.mean()) < 1e-5 and abs(v.std() - 1) < 1e-5
print("Preprocessing passed")
if __name__ == "__main__":
    import torch
    from cardiac.mri.dataset import ACDCVolumes
    from cardiac.mri.model import CardiacCNN3D
    pair = np.stack([v, v]).transpose(0, 3, 1, 2)
    ds = ACDCVolumes(np.stack([pair, pair]), np.array([1, -1]))
    assert len(ds) == 1
    image, label = ds[0]
    scores = CardiacCNN3D().eval()(image.unsqueeze(0))
    assert scores.shape == (1, 5)
    torch.nn.functional.cross_entropy(scores, label.reshape(1)).backward()
    print("Dataset, forward pass and backward pass passed")
