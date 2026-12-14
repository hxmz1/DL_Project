"""Unit tests for multimodal model.

Tests cover:
- Forward pass dimensions
- Missing modality handling
- Overfitting on a single batch
- Reproducibility with fixed seed
"""

from __future__ import annotations

import torch
import torch.nn as nn

import pytest

from src.common.config import load_config
from src.data import MultimodalDataset, get_datasets, create_text_collate
from src.models import MultimodalModel
from src.models.encoders.text_encoder import TextEncoder


@pytest.fixture
def config():
    """Load test configuration."""
    return load_config("configs/params.yaml")


@pytest.fixture
def model(config):
    """Create model instance."""
    return MultimodalModel(config)


@pytest.fixture
def sample_batch(config):
    """Create a sample batch for testing."""
    train_ds, _, _ = get_datasets(config)
    tokenizer = TextEncoder(
        model_name=config["model"]["encoders"]["text"]["name"],
        pretrained=False,
    ).get_tokenizer()

    collate_fn = create_text_collate(
        tokenizer,
        max_length=config["model"]["encoders"]["text"]["max_length"],
        padding="longest",
    )

    loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=4,
        shuffle=False,
        collate_fn=collate_fn,
    )
    batch = next(iter(loader))
    return batch


def test_model_forward_pass_shape(model, sample_batch):
    """Test that forward pass returns expected shape."""
    device = torch.device("cpu")
    model = model.to(device)
    model.eval()

    # Move batch to device
    inputs = sample_batch["inputs"]
    masks = sample_batch["mask"]
    labels = sample_batch["y"]

    for modality in inputs:
        if isinstance(inputs[modality], dict):
            for k, v in inputs[modality].items():
                inputs[modality][k] = v.to(device)
        elif isinstance(inputs[modality], torch.Tensor):
            inputs[modality] = inputs[modality].to(device)

    if masks:
        for modality in masks:
            masks[modality] = masks[modality].to(device)

    with torch.no_grad():
        logits = model(inputs, masks=masks)

    # Check output shape
    batch_size = labels.shape[0]
    num_classes = model.head.network[-1].out_features

    assert logits.shape == (batch_size, num_classes), \
        f"Expected shape ({batch_size}, {num_classes}), got {logits.shape}"


def test_model_forward_pass_missing_modality(model):
    """Test forward pass with missing modality."""
    config = load_config("configs/params.yaml")
    device = torch.device("cpu")

    # Create model with text modality only
    model = MultimodalModel(config).to(device)
    model.eval()

    batch_size = 2
    seq_len = 10
    hidden_dim = model.encoders["text"].output_dim

    # Text input only
    inputs = {
        "text": {
            "input_ids": torch.randint(0, 1000, (batch_size, seq_len)),
            "attention_mask": torch.ones(batch_size, seq_len, dtype=torch.long),
        }
    }
    masks = {"text": torch.ones(batch_size, dtype=torch.bool)}

    with torch.no_grad():
        logits = model(inputs, masks=masks)

    assert logits.shape == (batch_size, config.get("data", {}).get("num_classes", 24))


def test_model_overfit_single_batch(model, sample_batch, config):
    """Test that model can overfit a single batch (sanity check)."""
    device = torch.device("cpu")
    model = model.to(device)
    model.train()

    # Use only first batch
    inputs = sample_batch["inputs"]
    masks = sample_batch["mask"]
    labels = sample_batch["y"]

    for modality in inputs:
        if isinstance(inputs[modality], dict):
            for k, v in inputs[modality].items():
                inputs[modality][k] = v.to(device)
        elif isinstance(inputs[modality], torch.Tensor):
            inputs[modality] = inputs[modality].to(device)

    if masks:
        for modality in masks:
            masks[modality] = masks[modality].to(device)

    labels = labels.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    # Train on single batch for a few iterations
    initial_loss = None
    for i in range(20):
        optimizer.zero_grad()
        logits = model(inputs, masks=masks)
        loss = criterion(logits, labels.to(device))
        loss.backward()
        optimizer.step()

        if i == 0:
            initial_loss = loss.item()

    final_loss = loss.item()

    # Loss should decrease significantly
    assert final_loss < initial_loss * 0.5, \
        f"Model failed to overfit single batch: initial={initial_loss:.4f}, final={final_loss:.4f}"


def test_model_reproducibility(config):
    """Test that two runs with same seed give same results."""
    from src.common.config import PROJECT_ROOT
    from src.data import get_datasets, create_text_collate
    from src.models.encoders.text_encoder import TextEncoder

    def run_with_seed(seed):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        model = MultimodalModel(config)
        model.eval()

        train_ds, _, _ = get_datasets(config)
        tokenizer = TextEncoder(
            model_name=config["model"]["encoders"]["text"]["name"],
            pretrained=False,
        ).get_tokenizer()

        collate_fn = create_text_collate(
            tokenizer,
            max_length=config["model"]["encoders"]["text"]["max_length"],
            padding="longest",
        )

        loader = torch.utils.data.DataLoader(
            train_ds,
            batch_size=4,
            shuffle=False,
            collate_fn=collate_fn,
        )
        batch = next(iter(loader))

        inputs = batch["inputs"]
        masks = batch["mask"]

        for modality in inputs:
            if isinstance(inputs[modality], dict):
                for k, v in inputs[modality].items():
                    pass  # Keep on CPU
            elif isinstance(inputs[modality], torch.Tensor):
                pass

        with torch.no_grad():
            logits = model(inputs, masks=masks)
        return logits

    # Run twice with same seed
    logits1 = run_with_seed(42)
    logits2 = run_with_seed(42)

    # Should be identical (or very close due to floating point)
    assert torch.allclose(logits1, logits2, atol=1e-6), \
        "Model outputs differ with same seed - not reproducible"


def test_encoder_freeze_unfreeze():
    """Test encoder freeze/unfreeze functionality."""
    config = load_config("configs/params.yaml")
    encoder = TextEncoder(
        model_name=config["model"]["encoders"]["text"]["name"],
        pretrained=False,
        freeze=True,
    )

    # Check frozen
    for param in encoder.encoder.parameters():
        assert not param.requires_grad, "Encoder should be frozen"

    # Unfreeze
    encoder.unfreeze()
    for param in encoder.encoder.parameters():
        assert param.requires_grad, "Encoder should be unfrozen"

    # Freeze again
    encoder.freeze()
    for param in encoder.encoder.parameters():
        assert not param.requires_grad, "Encoder should be frozen again"


def test_fusion_module_output_dim():
    """Test intermediate fusion module output dimensions."""
    from src.models.fusion import get_intermediate_fusion_module

    input_dims = {"text": 256, "structured": 128}
    output_dim = 256

    for fusion_name in ["concat", "gated", "cross_attention"]:
        fusion = get_intermediate_fusion_module(
            name=fusion_name,
            input_dims=input_dims,
            output_dim=output_dim,
        )

        modalities = {
            "text": torch.randn(2, 256),
            "structured": torch.randn(2, 128),
        }

        output = fusion(modalities)
        assert output.shape == (2, output_dim), \
            f"{fusion_name} fusion: expected (2, {output_dim}), got {output.shape}"


def test_late_fusion_output_logits():
    """Test that LateFusion outputs logits directly."""
    from src.models.fusion import get_decision_fusion_module

    input_dims = {"text": 256, "structured": 128}
    num_classes = 24

    fusion = get_decision_fusion_module(
        name="late",
        input_dims=input_dims,
        num_classes=num_classes,
        weight_mode="fixed",
    )

    modalities = {
        "text": torch.randn(2, 256),
        "structured": torch.randn(2, 128),
    }

    output = fusion(modalities)
    # Late fusion outputs logits directly
    assert output.shape == (2, num_classes), \
        f"Late fusion: expected (2, {num_classes}), got {output.shape}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])