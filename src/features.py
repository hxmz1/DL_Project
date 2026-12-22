"""Cache the frozen DistilBERT representation of every CV (DVC stage ``features``).

The train split also gets augmented views; validation and test keep the original text only.
"""

from __future__ import annotations

import argparse
import random
import time

import torch

from src.common.config import PROJECT_ROOT, load_config
from src.data import get_training_augmentations, load_split
from src.models.encoders.text_encoder import TextBackbone, tokenize_windows
from src.training.engine import set_seed
from src.training.runner import pick_device


@torch.no_grad()
def embed(texts: list[str], backbone, tokenizer, settings: dict, batch_size: int, device) -> torch.Tensor:
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths, less padding
    output = torch.zeros(len(texts), backbone.dim)
    for start in range(0, len(order), batch_size):
        index = order[start:start + batch_size]
        tokens = tokenize_windows(tokenizer, [texts[i] for i in index], settings["max_length"], settings["max_windows"])
        output[index] = backbone(tokens["input_ids"].to(device), tokens["attention_mask"].to(device)).float().cpu()
    return output


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/params.yaml")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args(argv)
    config = load_config(args.config)
    set_seed(config["project"]["random_seed"])
    settings = config["model"]["encoders"]["text"]
    batch_size = int(config["features"]["batch_size"])
    device = pick_device(args.device)
    backbone = TextBackbone(settings["name"], settings["pooling"]).to(device).eval()
    tokenizer = TextBackbone.tokenizer(settings["name"])
    augmenter = get_training_augmentations(config)
    output = PROJECT_ROOT / config["paths"]["processed"]["features_dir"]
    output.mkdir(parents=True, exist_ok=True)

    for split in ("train", "validation", "test"):
        started = time.time()
        frame = load_split(config, split)
        texts = frame["Resume_str"].fillna("").astype(str).tolist()
        views = [embed(texts, backbone, tokenizer, settings, batch_size, device)]
        if split == "train" and augmenter:
            for _ in range(int(config["features"]["augmented_views"])):
                random.seed(config["project"]["random_seed"] + len(views))
                views.append(embed([augmenter(text) for text in texts], backbone, tokenizer, settings, batch_size, device))
        torch.save({"ids": [str(value) for value in frame["ID"]],
                    "present": torch.tensor([bool(text.strip()) for text in texts]),
                    "embeddings": torch.stack(views, dim=1)}, output / f"{split}.pt")
        print(f"{split}: {len(texts)} CVs, {len(views)} view(s), {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
