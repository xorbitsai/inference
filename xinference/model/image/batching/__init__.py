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

"""Generic continuous batching for diffusers text-to-image pipelines.

The feature is enabled by default for supported pipelines and can be disabled
with ``enable_image_batching=0``.  It falls back to the existing serial path
for anything it cannot safely handle.  See :mod:`.fusion` for the
forward-coalescing mechanism and :mod:`.scheduler` for admission control.
"""

from .config import ImageBatchingConfig
from .features import detect_pipeline_capability, request_ineligibility_reason
from .scheduler import (
    BatchingUnavailableError,
    DiffusionBatchScheduler,
    ImageBatchBackend,
    RequestCancelled,
)

__all__ = [
    "BatchingUnavailableError",
    "DiffusionBatchScheduler",
    "ImageBatchBackend",
    "ImageBatchingConfig",
    "RequestCancelled",
    "detect_pipeline_capability",
    "request_ineligibility_reason",
]
