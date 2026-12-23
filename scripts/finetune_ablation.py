"""Part C, frozen versus fine-tuned encoder: the last DistilBERT block is trained or not.

Both arms read the same input (first window of the CV, no text augmentation). The output of the
frozen blocks is cached, so only the last block is computed during training, which makes the
comparison affordable on a CPU.
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from src.evaluation import common, stats
from src.models import MultimodalModel
from src.training.engine import class_weights, set_seed

VARIANTS = ("unimodal-texte", common.FINAL)


@torch.no_grad()
def cache_hidden(config, split: str, backbone, tokenizer) -> tuple[torch.Tensor, torch.Tensor]:
    """Input of the last block for every CV: (CVs, tokens, 768) and the attention mask."""
    length = config["task5"]["finetune"]["max_length"]
    folder = ROOT / config["task5"]["cache_dir"]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"hidden_{split}_{length}.pt"
    if path.is_file():
        data = torch.load(path, weights_only=True)
        return data["hidden"], data["mask"]
    encoded = tokenizer(common.texts_of(config, split), truncation=True, max_length=length, padding="max_length",
                        return_tensors="pt")
    hidden = torch.zeros(len(encoded["input_ids"]), length, 768, dtype=torch.float16)
    for start in range(0, len(hidden), 16):
        ids = encoded["input_ids"][start:start + 16]
        mask = encoded["attention_mask"][start:start + 16]
        width = int(mask.sum(dim=1).max())
        output = backbone(input_ids=ids[:, :width], attention_mask=mask[:, :width], output_hidden_states=True)
        hidden[start:start + 16, :width] = output.hidden_states[-2].half()
    torch.save({"hidden": hidden, "mask": encoded["attention_mask"]}, path)
    print(f"cached {split}", flush=True)
    return hidden, encoded["attention_mask"]


def pooled(block, hidden, mask) -> torch.Tensor:
    width = int(mask.sum(dim=1).max())
    hidden, mask = hidden[:, :width].float(), mask[:, :width]
    output = block(hidden, attn_mask=mask)[-1]
    weights = mask.unsqueeze(-1).float()
    return (output * weights).sum(dim=1) / weights.sum(dim=1)


def run(config, settings, block, data, records, count, seed, unfreeze: bool, checkpoint: Path | None = None,
        labels_names: list | None = None) -> dict:
    set_seed(seed)
    options = config["task5"]["finetune"]
    block = copy.deepcopy(block)
    for parameter in block.parameters():
        parameter.requires_grad = unfreeze
    modalities = settings["model"]["modalities"]
    dims = {name: (768 if name == "text" else records["train"][0]["tabular"].shape[-1]) for name in modalities}
    model = MultimodalModel(settings, dims, count)
    training = settings["training"]
    groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": float(training["head_lr"])}]
    if unfreeze:
        groups.append({"params": list(block.parameters()), "lr": float(training["backbone_lr"])})
    optimizer = torch.optim.AdamW(groups, weight_decay=float(training["weight_decay"]))
    labels = torch.tensor([r["label"] for r in records["train"]])
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights(labels, count))
    table = {split: torch.stack([r["tabular"] for r in rows]) for split, rows in records.items()}
    fixed = {}
    if not unfreeze:
        block.eval()
        with torch.no_grad():
            fixed = {split: torch.cat([pooled(block, h[i:i + 32], m[i:i + 32]) for i in range(0, len(h), 32)])
                     for split, (h, m) in data.items()}

    def features(split, index):
        hidden, mask = data[split]
        return pooled(block, hidden[index], mask[index]) if unfreeze else fixed[split][index]

    def forward(split, index):
        inputs = {"text": features(split, index)}
        if "tabular" in modalities:
            inputs["tabular"] = table[split][index]
        masks = {name: torch.ones(len(index), dtype=torch.bool) for name in modalities}
        return model(inputs, masks, return_auxiliary=True)

    @torch.no_grad()
    def evaluate(split) -> float:
        model.eval()
        block.eval()
        size = len(records[split])
        output = torch.cat([forward(split, torch.arange(i, min(i + 32, size)))[0] for i in range(0, size, 32)])
        return stats.macro_f1(common.labels_of(records[split]), output.argmax(dim=1).numpy(), count)

    best, best_test, waited, history = -1.0, 0.0, 0, []
    generator = torch.Generator().manual_seed(seed)
    # The head alone needs more passes than a fine-tuning run; give both arms the same rule.
    for epoch in range(options["epochs"] if unfreeze else options["epochs"] * 5):
        model.train()
        block.train(unfreeze)
        for index in torch.randperm(len(labels), generator=generator).split(options["batch_size"]):
            logits, auxiliary = forward("train", index)
            loss = criterion(logits, labels[index])
            weight = float(settings["model"].get("auxiliary_loss_weight", 0.0))
            if weight and auxiliary:
                loss = loss + weight * sum(criterion(a, labels[index]) for a in auxiliary.values()) / len(auxiliary)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g["params"]], 1.0)
            optimizer.step()
        score = evaluate("validation")
        history.append(score)
        print(f"  {'affine' if unfreeze else 'fige'} seed {seed} epoch {epoch + 1}: val {score:.4f}", flush=True)
        if score > best:
            best, best_test, waited = score, evaluate("test"), 0
            if checkpoint:
                common.save_finetuned(checkpoint, model, block, settings, dims, labels_names)
        else:
            waited += 1
            if waited >= options["patience"] * (1 if unfreeze else 3):
                break
    return {"validation_macro_f1": best, "test_macro_f1": best_test, "epochs": len(history)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/params.yaml")
    args = parser.parse_args(argv)
    config = common.load_config(args.config)
    out = common.output_dir(config)
    name = config["model"]["encoders"]["text"]["name"]
    backbone = AutoModel.from_pretrained(name, attn_implementation="eager").eval()
    tokenizer = AutoTokenizer.from_pretrained(name)
    records, labels, _ = common.records_for(config)
    data = {split: cache_hidden(config, split, backbone, tokenizer) for split in records}
    block = backbone.transformer.layer[-1]
    params = common.best_params(config)
    report = {}
    for variant in VARIANTS:
        settings = common.variant_config(config, variant, params[variant])
        for unfreeze in (False, True):
            seeds = config["task5"]["finetune"]["seeds"]
            # The first fine-tuned seed is kept on disk: it is a candidate for the final model.
            keep = ROOT / config["task5"]["finetuned_dir"] / f"{variant}.pt"
            runs = [run(config, settings, block, data, records, len(labels), seed, unfreeze,
                        keep if unfreeze and seed == seeds[0] else None, labels)
                    for seed in seeds]
            key = f"{variant} - {'dernier bloc affiné' if unfreeze else 'encodeur figé'}"
            report[key] = {metric: {"mean": float(np.mean([r[metric] for r in runs])),
                                    "std": float(np.std([r[metric] for r in runs]))} for metric in runs[0]}
            report[key]["runs"] = runs
            print(key, report[key]["test_macro_f1"], flush=True)
            common.write_json(out / "finetune.json", report)


if __name__ == "__main__":
    main()
