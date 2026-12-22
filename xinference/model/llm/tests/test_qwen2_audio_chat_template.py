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

from ..utils import ChatModelMixin


def test_qwen2_audio_chat_template_keeps_chatml_line_breaks():
    # The vLLM engine renders the catalog template, the Transformers engine the
    # processor's template; both must produce this ChatML prompt.
    from .. import BUILTIN_LLM_FAMILIES

    family = next(
        f for f in BUILTIN_LLM_FAMILIES if f.model_name == "qwen2-audio-instruct"
    )
    mixin = ChatModelMixin()
    mixin.model_family = family
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio_url": "https://example.test/audio.wav"},
                {"type": "text", "text": "What does the speaker say?"},
            ],
        }
    ]

    prompt = mixin.get_full_context(messages, family.chat_template)

    assert prompt == (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\nAudio 1: <|audio_bos|><|AUDIO|><|audio_eos|>\n"
        "What does the speaker say?<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
