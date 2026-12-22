# Copyright 2022-2026 Xinference Holdings Pte. Ltd
import json
import logging
from pathlib import Path
from typing import List, Optional, Set, Union

from ..cache_manager import CacheManager
from ..core import CacheableModelSpec
from ..custom import ModelRegistry, flatten_builtin_families
from ..utils import is_valid_model_name, is_valid_model_uri
from . import load_model_family_from_json
from .core import BUILTIN_DECISION_MODELS, DecisionFamily

logger = logging.getLogger(__name__)


def _registration_directory() -> Path:
    from ...constants import XINFERENCE_MODEL_DIR

    return Path(XINFERENCE_MODEL_DIR) / "v2" / "decision"


class CustomDecisionFamily(DecisionFamily):
    @classmethod
    def parse_raw(cls, raw, **kwargs):
        families = {}
        row = json.loads(raw)
        if not isinstance(row, dict):
            raise ValueError("Expected one Decision family object.")
        try:
            load_model_family_from_json([row], families)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(
                "Invalid Decision family or model specifications."
            ) from exc
        return cls(**families[row["model_name"]][0].dict())


class DecisionModelRegistry(ModelRegistry):
    model_type = "decision"

    def __init__(self):
        super().__init__()
        self.families: dict[str, DecisionFamily] = {}

    def find_model(self, model_name: str) -> Optional[DecisionFamily]:
        return self.families.get(model_name)

    def get_custom_models(self):
        with self.lock:
            return list(self.families.values())

    def get_builtin_model_families(self) -> List[DecisionFamily]:
        return flatten_builtin_families(BUILTIN_DECISION_MODELS)

    def get_cache_dirs(self, model_family: DecisionFamily) -> Set[str]:
        return {
            CacheManager.get_cache_dir_for_family(spec)
            for spec in model_family.model_specs
        }

    def restore_custom_models(self, models):
        with self.lock:
            self.families.clear()
            self.families.update((model.model_name, model) for model in models)

    def register(
        self, model_spec: Union[CacheableModelSpec, DecisionFamily], persist: bool
    ):
        from .core import _ENGINE_REQUIREMENTS

        if not isinstance(model_spec, DecisionFamily):
            raise ValueError("Expected a Decision family.")
        name = model_spec.model_name
        if not is_valid_model_name(name):
            raise ValueError(f"Invalid model name {name}.")
        if not model_spec.model_specs:
            raise ValueError("A Decision family requires at least one specification.")
        for spec in model_spec.model_specs:
            if (
                spec.model_name != name
                or not spec.engines
                or any(engine not in _ENGINE_REQUIREMENTS for engine in spec.engines)
            ):
                raise ValueError("Invalid Decision model specification.")
            uri = getattr(spec, "model_uri", None)
            if uri and not is_valid_model_uri(uri):
                raise ValueError(f"Invalid model URI {uri}.")
        with self.lock:
            if name in BUILTIN_DECISION_MODELS or name in self.families:
                raise ValueError(f"Model name conflicts with existing model {name}")
            model_spec.is_builtin = False
            for spec in model_spec.model_specs:
                spec.custom_registration = True
            self.check_cache_identity(model_spec)
            if persist:
                directory = _registration_directory()
                directory.mkdir(parents=True, exist_ok=True)
                target = directory / f"{name}.json"
                staged = target.with_suffix(".tmp")
                staged.write_text(model_spec.json(), encoding="utf-8")
                staged.replace(target)
            self.families[name] = model_spec

    def unregister(self, model_name, raise_error=True, remove_file=True):
        with self.lock:
            if model_name not in self.families:
                if raise_error:
                    raise ValueError(f"Model {model_name} not found")
                return
            if remove_file:
                (_registration_directory() / f"{model_name}.json").unlink(
                    missing_ok=True
                )
            del self.families[model_name]


registry = DecisionModelRegistry()
register_decision = registry.register
unregister_decision = registry.unregister


def install_custom_decision():
    for path in _registration_directory().glob("*.json"):
        try:
            register_decision(
                DecisionFamily.parse_raw(path.read_text(encoding="utf-8")), False
            )
        except (OSError, ValueError):
            logger.warning(
                "Could not load Decision registration from %s", path, exc_info=True
            )


def generate_decision_description(family: DecisionFamily):
    return {family.model_name: [spec.to_version_info() for spec in family.model_specs]}
