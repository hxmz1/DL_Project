"""Model tests required by Task 4: shapes, missing modality, overfit, reproducibility."""
import copy

import pytest
import torch

from src.common.config import load_config
from src.data import MultimodalDataset, collate_batch
from src.models import MultimodalModel
from src.models.fusion import GatedFusion
from src.training.engine import set_seed

DIMS = {"text": 768, "tabular": 33}
VARIANTS = ["gated", "concat", "late", "cross_attention"]


def make_config(fusion="gated", modalities=("text", "tabular")):
    config = copy.deepcopy(load_config())
    config["model"]["modalities"] = list(modalities)
    config["model"]["fusion"]["name"] = fusion
    return config


def make_batch(n=8, classes=4, seed=0):
    generator = torch.Generator().manual_seed(seed)
    records = [
        {"id": str(i), "text": torch.randn(768, generator=generator),
         "tabular": torch.randn(33, generator=generator), "label": i % classes}
        for i in range(n)
    ]
    return collate_batch([MultimodalDataset(records)[i] for i in range(n)])


@pytest.mark.parametrize("fusion", VARIANTS)
def test_forward_shape_on_dataloader_batch(fusion):
    batch = make_batch()
    model = MultimodalModel(make_config(fusion), DIMS, num_classes=4).eval()
    assert model(batch["inputs"], batch["mask"]).shape == (8, 4)


@pytest.mark.parametrize("fusion", VARIANTS)
@pytest.mark.parametrize("absent", ["text", "tabular"])
def test_absent_modality_is_really_ignored(fusion, absent):
    batch = make_batch()
    model = MultimodalModel(make_config(fusion), DIMS, num_classes=4).eval()
    mask = dict(batch["mask"], **{absent: torch.zeros(8, dtype=torch.bool)})
    other_values = dict(batch["inputs"], **{absent: torch.randn_like(batch["inputs"][absent])})
    with torch.no_grad():
        first = model(batch["inputs"], mask)
        second = model(other_values, mask)
    assert torch.isfinite(first).all()
    torch.testing.assert_close(first, second)


def test_gate_is_a_vector_gate_between_two_modalities():
    fusion = GatedFusion({"text": 16, "tabular": 16}, output_dim=16)
    fused = fusion({"text": torch.randn(3, 16), "tabular": torch.randn(3, 16)})
    assert fused.shape == (3, 16) and fusion.last_gate.shape == (3, 16)


def test_modality_dropout_never_removes_every_modality():
    model = MultimodalModel(make_config(), DIMS, num_classes=4)
    model.modality_dropout = 0.9
    model.train()
    torch.manual_seed(0)
    full = {"text": torch.ones(64, dtype=torch.bool), "tabular": torch.ones(64, dtype=torch.bool)}
    for _ in range(50):
        dropped = model.drop_modalities(full)
        assert (dropped["text"] | dropped["tabular"]).all()


def test_modality_dropout_is_inactive_with_a_single_modality():
    model = MultimodalModel(make_config(modalities=("text",)), DIMS, num_classes=4)
    model.modality_dropout = 0.9
    model.train()
    full = {"text": torch.ones(64, dtype=torch.bool)}
    assert model.drop_modalities(full)["text"].all()


@pytest.mark.parametrize("fusion", ["gated", "concat", "late"])
def test_overfits_a_single_batch(fusion):
    set_seed(0)
    batch = make_batch()
    config = make_config(fusion)
    config["model"]["modality_dropout"] = 0.0
    model = MultimodalModel(config, DIMS, num_classes=4).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    for _ in range(80):
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(batch["inputs"], batch["mask"]), batch["y"])
        loss.backward()
        optimizer.step()
    model.eval()
    final = torch.nn.functional.cross_entropy(model(batch["inputs"], batch["mask"]), batch["y"])
    assert final.item() < 0.05


def test_two_trainings_with_the_same_seed_are_identical():
    def run():
        set_seed(123)
        batch = make_batch()
        model = MultimodalModel(make_config(), DIMS, num_classes=4).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        for _ in range(5):
            optimizer.zero_grad()
            torch.nn.functional.cross_entropy(model(batch["inputs"], batch["mask"]), batch["y"]).backward()
            optimizer.step()
        return model.eval()(batch["inputs"], batch["mask"])

    torch.testing.assert_close(run(), run(), rtol=0, atol=0)


def test_augmentation_only_applies_to_the_training_dataset():
    record = {"id": "1", "text": torch.stack([torch.zeros(768), torch.ones(768)]),
              "tabular": torch.zeros(33), "label": 0}
    torch.manual_seed(0)
    evaluation = MultimodalDataset([record])
    assert all(evaluation[0]["inputs"]["text"].sum() == 0 for _ in range(20))
    training = MultimodalDataset([record], augment=True, tabular_noise=0.1)
    assert any(training[0]["inputs"]["text"].sum() > 0 for _ in range(20))
    assert training[0]["inputs"]["tabular"].abs().sum() > 0
