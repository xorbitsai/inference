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

import pytest
from transformers.utils.chat_template_utils import render_jinja_template

from ..utils import ChatModelMixin

MESSAGES = [
    {"role": "user", "content": "2 < 3?"},
    {"role": "assistant", "content": "Yes, 2 < 3 & 3 > 2"},
    {"role": "user", "content": "And 你好?"},
]


# Models such as Qwen3.6, Qwen3.8 and Mistral-7B-Instruct-v0.2 mark the assistant
# text of their official templates this way. The tag must not change the prompt.
@pytest.mark.parametrize(
    "template",
    [
        "{% for m in messages %}{% if m.role == 'assistant' %}"
        "{% generation %}{{ m.content }}</s>{% endgeneration %}"
        "{% else %}[INST] {{ m.content }} [/INST]{% endif %}{% endfor %}",
        # Whitespace control, as in the Qwen templates.
        "{%- for m in messages %}\n"
        "    {{- '<|im_start|>' + m.role + '\\n' }}\n"
        "    {%- if m.role == 'assistant' %}\n"
        "        {%- generation %}\n"
        "            {{- m.content }}\n"
        "            {%- if not loop.last %}{{- '<|im_end|>' }}{%- endif %}\n"
        "        {%- endgeneration %}\n"
        "    {%- else %}\n"
        "        {{- m.content + '<|im_end|>' }}\n"
        "    {%- endif %}\n"
        "    {{- '\\n' }}\n"
        "{%- endfor %}\n"
        "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}",
        # A variable set inside the block is not visible after it.
        "{% set end = 'a' %}{% generation %}{% set end = 'b' %}{{ end }}"
        "{% endgeneration %}{{ end }}",
    ],
    ids=["inline", "whitespace-control", "scope"],
)
def test_generation_tag_renders_as_in_transformers(template):
    expected, _ = render_jinja_template(
        conversations=[MESSAGES], chat_template=template, add_generation_prompt=True
    )
    prompt = ChatModelMixin._compile_jinja_template(template).render(
        messages=MESSAGES, add_generation_prompt=True
    )
    assert prompt == expected[0]
