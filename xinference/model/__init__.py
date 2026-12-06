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

import os


def _install():
    from . import audio, embedding, image, llm, rerank
    from .decision import register_builtin_model as decision_install
    from .decision.custom import install_custom_decision
    from .flexible import _install as flexible_install
    from .three_d import register_builtin_model as three_d_install
    from .video import _install as video_install
    from .world import _install as world_install

    custom_model_modules = (llm, audio, embedding, image, rerank)
    for module in custom_model_modules:
        module._install(restore_custom=False)
    flexible_install()
    video_install()
    world_install()
    three_d_install()
    decision_install()
    # Registrations share cache paths across model types. Always load every
    # built-in catalog before validating models saved in an earlier process.
    for module in custom_model_modules:
        module.register_custom_model()
    install_custom_decision()


# The worker resolves the engine and serializes the selected adapter into the
# model subpool. Its existing process identity also covers the engine children.
if not os.environ.get("XINFERENCE_MODEL_UID"):
    _install()
del _install
