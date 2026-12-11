from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sd_task.task_runner import device_placement


@pytest.mark.parametrize("offload_device", ["cpu", "disk", torch.device("meta")])
def test_auto_map_rejects_offload(offload_device):
    component = torch.nn.Module()
    component.hf_device_map = {"encoder": 0, "decoder": offload_device}

    with pytest.raises(RuntimeError, match="Component transformer must run entirely on CUDA"):
        device_placement.validate_cuda_placement("transformer", component)


def test_move_preserves_auto_map_and_moves_remaining_components(monkeypatch):
    monkeypatch.setattr(device_placement, "use_multi_gpu", lambda: True)
    monkeypatch.setattr(device_placement.utils, "get_accelerator", lambda: "cuda")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    sharded = torch.nn.Module()
    sharded.hf_device_map = {"encoder": 0, "decoder": 1}
    sharded.to = Mock(side_effect=AssertionError("A dispatched model must retain its devices"))
    unsharded = torch.nn.Module()
    unsharded.to = Mock()
    pipeline = SimpleNamespace(
        components={"transformer": sharded, "vae": unsharded, "tokenizer": object()},
        to=Mock(side_effect=AssertionError("The pipeline must retain its devices")),
    )

    assert device_placement.move_pipeline_to_device(pipeline, "Image") is pipeline
    assert device_placement.validate_cuda_placement("transformer", sharded) == {
        "cuda:0",
        "cuda:1",
    }
    unsharded.to.assert_called_once_with(torch.device("cuda"))
    sharded.to.assert_not_called()
    pipeline.to.assert_not_called()
