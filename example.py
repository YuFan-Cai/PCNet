"""Run one synthetic window to check the complete inference path."""
import numpy as np
import torch

from pcnet import load_model, prepare


def main():
    # Arbitrary feature values exercise the API. They have no geophysical meaning.
    pre = np.full((2, 128, 128), -12, dtype=np.float32)
    post = pre.copy()
    post[:, 48:80, :] -= 6
    kl = np.zeros_like(pre)
    kl[:, 48:80, :] = 1.0
    bands = np.zeros((16, 128, 128), np.float32)
    bands[:, 48:80, :] = 0.3
    gsw = np.zeros((128, 128), np.float32)
    gsw[:, :12] = 90
    inputs = prepare("urban", pre, post, kl, bands, gsw)
    model = load_model("urban", seed=42)
    with torch.inference_mode():
        result = model(*inputs)
    print("Output shape", tuple(result.flood.shape))
    print("Finite probabilities", result.probability.isfinite().all().item())
    print("Predictions in excluded area", result.flood[..., :12].sum().item())


if __name__ == "__main__":
    main()
