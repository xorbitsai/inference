# Copyright 2022-2026 Xinference Holdings Pte. Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# CI: linux

import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from ..peft_utils import skip_peft_gptqmodel_probes


@pytest.mark.parametrize("injection_fails", [False, True])
def test_peft_gptqmodel_probes_are_restored(monkeypatch, injection_fails):
    lora = ModuleType("peft.tuners.lora")
    awq_probe = Mock(side_effect=ImportError("incompatible version of gptqmodel"))
    gptq_probe = Mock(side_effect=ImportError("incompatible version of gptqmodel"))
    lora.awq = SimpleNamespace(is_gptqmodel_available=awq_probe)
    lora.gptq = SimpleNamespace(is_gptqmodel_available=gptq_probe)
    monkeypatch.setitem(sys.modules, lora.__name__, lora)

    expected = pytest.raises(RuntimeError, match="adapter failed")
    with expected if injection_fails else nullcontext():
        with skip_peft_gptqmodel_probes():
            assert lora.awq.is_gptqmodel_available() is False
            assert lora.gptq.is_gptqmodel_available() is False
            if injection_fails:
                raise RuntimeError("adapter failed")

    assert lora.awq.is_gptqmodel_available is awq_probe
    assert lora.gptq.is_gptqmodel_available is gptq_probe
    for dispatcher in (lora.awq, lora.gptq):
        with pytest.raises(ImportError, match="incompatible version of gptqmodel"):
            dispatcher.is_gptqmodel_available()


@pytest.mark.parametrize("quantized", [False, True])
def test_fireredasr2_llm_scopes_gptqmodel_probe_for_unquantized_lora(
    monkeypatch, quantized
):
    for dependency in ("kaldiio", "kaldi_native_fbank", "sentencepiece", "torchaudio"):
        pytest.importorskip(dependency)
    import peft
    import torch
    from peft.tuners.lora import awq, gptq
    from transformers import AutoModelForCausalLM, Qwen2Config

    from ...thirdparty.fireredasr2.models.fireredasr_llm import FireRedAsrLlm
    from ...thirdparty.fireredasr2.tokenizer.llm_tokenizer import LlmTokenizerWrapper

    error = "Found an incompatible version of gptqmodel"
    inherited_probe = Mock(side_effect=ImportError(error))
    monkeypatch.setattr(awq, "is_gptqmodel_available", inherited_probe, raising=False)
    monkeypatch.setattr(gptq, "is_gptqmodel_available", inherited_probe, raising=False)
    original_inject = peft.get_peft_model

    def inject(model, config):
        awq.is_gptqmodel_available()
        gptq.is_gptqmodel_available()
        return original_inject(model, config)

    monkeypatch.setattr(peft, "get_peft_model", inject)
    qwen = AutoModelForCausalLM.from_config(
        Qwen2Config(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            vocab_size=32,
        )
    )
    if quantized:
        qwen.hf_quantizer = object()
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: qwen)
    monkeypatch.setattr(
        FireRedAsrLlm,
        "load_encoder",
        lambda _: (torch.nn.Identity(), qwen.config.hidden_size),
    )
    token_ids = {"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2, "<speech>": 3}
    tokenizer = SimpleNamespace(pad_token_id=0, convert_tokens_to_ids=token_ids.get)
    monkeypatch.setattr(LlmTokenizerWrapper, "build_llm_tokenizer", lambda _: tokenizer)
    args = SimpleNamespace(
        encoder_path="unused",
        llm_dir="unused",
        freeze_encoder=False,
        use_flash_attn=False,
        use_fp16=False,
        freeze_llm=False,
        use_lora=True,
        encoder_downsample_rate=2,
    )

    if quantized:
        with pytest.raises(ImportError, match=error):
            FireRedAsrLlm.from_args(args)
    else:
        model = FireRedAsrLlm.from_args(args)
        assert isinstance(model.llm, peft.PeftModel)
        inherited_probe.assert_not_called()

    assert awq.is_gptqmodel_available is inherited_probe
    assert gptq.is_gptqmodel_available is inherited_probe
