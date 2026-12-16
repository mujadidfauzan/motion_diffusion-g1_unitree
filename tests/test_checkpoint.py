import pytest
import torch

from humodiff.training.checkpoint import SCHEMA_VERSION, load_checkpoint, save_checkpoint, validate_resume


def test_atomic_checkpoint_replacement_and_roundtrip(tmp_path):
    path = tmp_path / "checkpoints" / "last.pt"
    base = {
        "schema_version": SCHEMA_VERSION, "completed_epoch": 1, "global_step": 2,
        "model_state_dict": {"weight": torch.tensor([1.0, 2.0])},
        "compatibility": {"model": {"horizon": 60}, "dataset_fingerprint": "pilot"},
    }
    save_checkpoint(path, base)
    read = load_checkpoint(path)
    assert read["global_step"] == 2
    torch.testing.assert_close(read["model_state_dict"]["weight"], base["model_state_dict"]["weight"])
    save_checkpoint(path, {**base, "completed_epoch": 2, "global_step": 4})
    assert load_checkpoint(path)["completed_epoch"] == 2
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("field", ["model", "dataset_fingerprint", "training", "dataloader", "device"])
def test_resume_rejects_incompatible_metadata(field):
    compatibility = {"model": "a", "dataset_fingerprint": "b", "training": "c", "dataloader": "d", "device": "cpu"}
    state = {"compatibility": compatibility, "completed_epoch": 2}
    validate_resume(state, compatibility, 4)
    with pytest.raises(ValueError, match=f"Incompatible resume {field}"):
        validate_resume(state, {**compatibility, field: "changed"}, 4)


def test_resume_rejects_earlier_epoch_target_and_unknown_schema(tmp_path):
    with pytest.raises(ValueError, match="precede"):
        validate_resume({"compatibility": {}, "completed_epoch": 3}, {}, 2)
    path = tmp_path / "last.pt"
    save_checkpoint(path, {"schema_version": 0})
    with pytest.raises(ValueError, match="schema"):
        load_checkpoint(path)
