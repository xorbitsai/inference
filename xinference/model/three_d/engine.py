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
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Protocol,
    Tuple,
    Type,
    Union,
)

from ..cache_manager import CacheManager
from .hunyuan3d_engine import Hunyuan3DNativeEngine
from .pixal3d_engine import Pixal3DNativeEngine
from .trellis2_engine import Trellis2NativeEngine

if TYPE_CHECKING:
    from .core import ThreeDModelFamilyV1

THREE_D_ENGINES: Dict[str, Dict[str, List[dict]]] = {}


class ThreeDEngine(Protocol):
    @classmethod
    def match(cls, family: "ThreeDModelFamilyV1") -> bool: ...

    @classmethod
    def check_host(cls) -> Union[Literal[True], Tuple[Literal[False], str]]: ...

    @classmethod
    def model_class(cls) -> Callable[[str, str, "ThreeDModelFamilyV1"], Any]: ...


SUPPORTED_ENGINES: Dict[str, List[Type[ThreeDEngine]]] = {
    "native": [Hunyuan3DNativeEngine, Trellis2NativeEngine, Pixal3DNativeEngine],
}


def get_supported_engines_for_model(
    families: List["ThreeDModelFamilyV1"],
) -> Dict[str, List[Type[ThreeDEngine]]]:
    return {
        engine: matched
        for engine, classes in SUPPORTED_ENGINES.items()
        if (matched := [cls for cls in classes if any(cls.match(f) for f in families)])
    }


def create_three_d_cache_manager(family: "ThreeDModelFamilyV1") -> CacheManager:
    for engine_class in SUPPORTED_ENGINES.get(family.model_engine, []):
        if engine_class.match(family):
            factory = getattr(engine_class, "cache_manager", CacheManager)
            return factory(family)
    return CacheManager(family)


def get_three_d_engine_class(
    family: "ThreeDModelFamilyV1", engine: str
) -> Type[ThreeDEngine]:
    for cls in SUPPORTED_ENGINES.get(engine, []):
        if cls.match(family):
            return cls
    raise ValueError(f"3D model {family.model_name} cannot run on engine {engine}")


def generate_engine_config_by_model_name(family: "ThreeDModelFamilyV1") -> None:
    for engine, classes in get_supported_engines_for_model([family]).items():
        engines = THREE_D_ENGINES.setdefault(family.model_name, {})
        engines.setdefault(
            engine,
            [
                {
                    "model_name": family.model_name,
                    "model_format": family.model_format,
                    "three_d_class": classes[0],
                }
            ],
        )
