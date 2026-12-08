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

from collections.abc import Iterator
from contextlib import contextmanager
from threading import RLock

_PEFT_GPTQ_PROBE_LOCK = RLock()


@contextmanager
def skip_peft_gptqmodel_probes() -> Iterator[None]:
    """Skip unrelated GPTQModel probes during LoRA injection."""
    from peft.tuners.lora import awq, gptq

    # The model environment can inherit an incompatible GPTQModel from the
    # worker. PEFT probes it before reaching the adapter's actual dispatcher.
    with _PEFT_GPTQ_PROBE_LOCK:
        probes = [
            (module, module.is_gptqmodel_available)
            for module in (awq, gptq)
            if hasattr(module, "is_gptqmodel_available")
        ]
        for module, _ in probes:
            module.is_gptqmodel_available = lambda: False
        try:
            yield
        finally:
            for module, original in probes:
                module.is_gptqmodel_available = original
