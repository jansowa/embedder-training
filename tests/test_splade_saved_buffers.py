from types import SimpleNamespace

import pytest


def test_saved_nonpersistent_position_ids_are_verified_and_corruption_is_rejected(tmp_path):
    import torch
    from safetensors.torch import save_file
    from transformers import RobertaConfig, RobertaForMaskedLM
    from training.backends.splade_checkpoint_compat import restore_and_verify_mlm_weights
    model = RobertaForMaskedLM(RobertaConfig(vocab_size=19, hidden_size=8, num_hidden_layers=1,
                                           num_attention_heads=2, intermediate_size=16, max_position_embeddings=16))
    name = "roberta.embeddings.position_ids"
    buffers = dict(model.named_buffers())
    assert name not in model.state_dict() and name in buffers
    tensors = {k: v.clone() for k, v in model.state_dict().items()}
    tensors[name] = buffers[name].clone()
    path = tmp_path / "model.safetensors"
    save_file(tensors, str(path))
    result = restore_and_verify_mlm_weights([SimpleNamespace(auto_model=model)], tmp_path)
    assert result["verified_tensors"] == len(tensors)
    tensors[name][0, 0] += 1
    save_file(tensors, str(path))
    with pytest.raises(ValueError, match="position_ids"):
        restore_and_verify_mlm_weights([SimpleNamespace(auto_model=model)], tmp_path)
