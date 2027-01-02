# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CFG-free pipeline for the distilled DreamLite2 Mobile checkpoint."""

from .pipeline_dreamlite2 import DreamLite2Pipeline


class DreamLite2MobilePipeline(DreamLite2Pipeline):
    """Run the distilled weights with four CFG-free denoising steps by default.

    The Mobile checkpoint has the same transformer architecture as Base but
    different learned weights and a different inference contract: it does not
    use text-to-image CFG or the three-branch Edit/Compose CFG pass.
    """

    default_num_inference_steps = 4
    default_guidance_scale = 1.0
    cfg_free = True


__all__ = ["DreamLite2MobilePipeline"]
