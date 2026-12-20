"""Extract frozen bilingual language-conditioned features without pose supervision."""

from time import perf_counter

import numpy as np
import torch

import continuous_data as data
import vla_model as vm


@torch.inference_mode()
def embed(images, instructions, frames):
    processor, net = vm.load(adapter="bilingual")
    ids, mask = vm.tokens(processor, instructions)
    vocab = vm.vocabulary(processor, net)
    features = vm.encode(processor, net, images)
    h = torch.cat(
        [
            vm.forward(net, features[frames[s : s + 24]], ids[s : s + 24], mask[s : s + 24])
            for s in range(0, len(frames), 24)
        ]
    )
    return h.cpu().numpy(), (h @ vocab.T).cpu().numpy()


def main():
    rows = data.read("labels")
    images = np.load(data.OUT / "images.npz")["rgb"]
    t = perf_counter()
    h, scores = embed(images, [r["instruction"] for r in rows], [int(r["frame"]) for r in rows])
    np.savez_compressed(data.OUT / "features.npz", hidden=h, logits=scores)
    print(h.shape, round(perf_counter() - t, 2), "seconds")


if __name__ == "__main__":
    main()
