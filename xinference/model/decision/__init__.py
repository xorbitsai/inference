"""Registration for dedicated decision models."""

import logging
from pathlib import Path

from ..._model_catalog import load_model_catalog
from ...constants import XINFERENCE_MODEL_DIR
from ..custom import ModelRegistry
from .core import DecisionModelSpec

logger = logging.getLogger(__name__)


class DecisionModelRegistry(ModelRegistry):
    model_type = "decision"


registry = DecisionModelRegistry()
BUILTIN_DECISION_MODELS: dict[str, DecisionModelSpec] = {}


def register_decision(model_spec: DecisionModelSpec, persist: bool):
    registry.register(model_spec, persist)


def unregister_decision(model_name: str, raise_error: bool = True):
    registry.unregister(model_name, raise_error)


def match_decision_model(model_name: str) -> DecisionModelSpec | None:
    return BUILTIN_DECISION_MODELS.get(model_name) or registry.find_model(model_name)


def _install():
    for record in load_model_catalog(Path(__file__).resolve().parent / "models"):
        spec = DecisionModelSpec.parse_obj(record)
        BUILTIN_DECISION_MODELS[spec.model_name] = spec
    registry.builtin_models = list(BUILTIN_DECISION_MODELS)
    directory = Path(XINFERENCE_MODEL_DIR) / "v2" / "decision"
    for path in sorted(directory.glob("*.json")):
        try:
            spec = DecisionModelSpec.parse_raw(path.read_text(encoding="utf-8"))
            register_decision(spec, persist=False)
        except Exception:
            logger.warning(
                "Failed to read decision registration %s", path, exc_info=True
            )


def generate_decision_description(spec: DecisionModelSpec) -> dict:
    return {spec.model_name: [spec.to_version_info()]}
