import numpy as np
import pytest
import torch
from torch.utils.data import SequentialSampler, WeightedRandomSampler

from humodiff.data.dataloader import DataLoaderConfig, create_dataloaders, load_dataloader_config, training_sample_weights
from humodiff.data.dataset import DEFAULT_PROCESSED_DIR, MotionDataset
from humodiff.data.processed_verification import inspect_sampling


def test_default_config_and_training_only_weights():
    config = load_dataloader_config()
    assert config == DataLoaderConfig()
    train, validation = create_dataloaders(config=config)
    assert isinstance(train.sampler, WeightedRandomSampler)
    assert train.sampler.replacement and train.sampler.num_samples == 460
    weights = training_sample_weights(train.dataset)
    labels = train.dataset.labels
    for class_id, count in enumerate((256, 60, 144)):
        assert torch.all(weights[labels == class_id] == 1 / count)
        assert weights[labels == class_id].sum().item() == pytest.approx(1)
    with pytest.raises(ValueError, match="training split"):
        training_sample_weights(validation.dataset)


@pytest.mark.parametrize("mode", ["standard", "balanced"])
def test_sampler_reproduces_order_and_changes_epochs(mode):
    config = DataLoaderConfig(seed=123, train_sampling=mode)
    train, _ = create_dataloaders(config=config)
    other, _ = create_dataloaders(config=config)
    first = list(train.sampler)
    second = list(train.sampler)
    assert first == list(other.sampler)
    assert second == list(other.sampler)
    assert first != second
    if mode == "standard":
        assert sorted(first) == list(range(460))
    else:
        assert len(set(first)) < 460
    train, _ = create_dataloaders(config=config)
    repeat, _ = create_dataloaders(config=config)
    first_labels = torch.cat([classes for _, classes in train])
    assert torch.equal(first_labels, torch.cat([classes for _, classes in repeat]))
    assert not torch.equal(first_labels, torch.cat([classes for _, classes in train]))


def test_sampling_100_epochs_reaches_uniform_probabilities():
    result = inspect_sampling(DEFAULT_PROCESSED_DIR, DataLoaderConfig(), 100)
    balanced = result["training_samplers"]["balanced"]
    assert sum(balanced["counts"].values()) == 460 * 100
    assert list(balanced["probabilities"].values()) == pytest.approx([1 / 3] * 3, abs=0.01)
    assert result["training_samplers"]["standard"]["counts"] == {"walk": 25600, "jump": 6000, "run": 14400}


def test_batch_contract_and_validation_coverage():
    train, validation = create_dataloaders()
    assert len(train) == 8 and len(validation) == 6
    assert isinstance(validation.sampler, SequentialSampler)
    assert list(validation.sampler) == list(range(344))
    for loader, counts in ((train, [64] * 7 + [12]), (validation, [64] * 5 + [24])):
        batches = list(loader)
        for (motion, labels), count in zip(batches, counts, strict=True):
            assert motion.shape == (count, 60, 36) and motion.dtype == torch.float32
            assert labels.shape == (count,) and labels.dtype == torch.int64
            assert np.isfinite(motion.numpy()).all()
    y = torch.cat([labels for _, labels in validation])
    assert torch.equal(y, MotionDataset(split="validation").labels)
    assert torch.bincount(y).tolist() == [58, 18, 268]


def test_drop_last_applies_only_to_training():
    train, validation = create_dataloaders(config=DataLoaderConfig(drop_last=True))
    assert len(train) == 7
    assert len(validation) == 6
    assert sum(len(labels) for _, labels in validation) == 344


@pytest.mark.parametrize("options", [{"batch_size": 0}, {"num_workers": -1}, {"seed": True}, {"train_sampling": "unknown"}])
def test_rejects_invalid_config(options):
    with pytest.raises(ValueError):
        DataLoaderConfig(**options)
