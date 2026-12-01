"""Dependency-free readers and conversion tools for built-in model catalogs.

Run this file directly when preparing catalog exports, without importing
Xinference or installing any model engines. Strict authoring validation uses
the optional jsonschema dependency; split/export and structural checks do not.
"""

import sys

if __name__ == "__main__":
    # Direct execution must not let xinference/types.py shadow stdlib types.
    sys.path.pop(0)

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, List, Union

_FILENAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\.json\Z")
MODEL_KINDS = (
    "llm",
    "embedding",
    "rerank",
    "image",
    "audio",
    "video",
    "world",
    "3d",
    "decision",
)


def model_package_name(model_type: str) -> str:
    """Map a catalog type to its bundled Python package."""
    return "three_d" if model_type == "3d" else model_type


def _read_json(path: Path):
    if path.is_symlink():
        raise ValueError(f"Catalog files must not be symlinks: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read model catalog {path}: {exc}") from exc


def _records(path: Path) -> List[Dict[str, Any]]:
    data = _read_json(path)
    if not isinstance(data, list) or any(not isinstance(x, dict) for x in data):
        raise ValueError(f"{path} must contain a list of model records")
    return data


def _model_name(record: Dict[str, Any]) -> str:
    # World models may contain named variants under one family.
    name = record.get("model_name") or record.get("model_family")
    if not isinstance(name, str):
        raise ValueError(f"Invalid catalog model name: {name!r}")
    model_filename(name)
    return name


def model_filename(name: Any) -> str:
    filename = f"{name}.json"
    if not isinstance(name, str) or not _FILENAME.fullmatch(filename):
        raise ValueError(f"Invalid catalog model name: {name!r}")
    return filename


def validate_model_file(filename: str, records: Any) -> List[Dict[str, Any]]:
    if not _FILENAME.fullmatch(filename):
        raise ValueError(f"Invalid catalog filename: {filename}")
    if not isinstance(records, list) or any(
        not isinstance(record, dict) or _model_name(record) + ".json" != filename
        for record in records
    ):
        raise ValueError(f"Model name does not match {filename}")
    return records


def load_model_catalog(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Read a split directory or an aggregate JSON file.

    Discover model files in stable, case-insensitive filename order. Preserve
    record order within each file, where engine/spec preference can matter.
    Return fresh records: runtime loaders normalize/mutate their input.
    """
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f"Catalog paths must not be symlinks: {path}")
    if not path.is_dir():
        return _records(path)
    seen = set()
    result = []
    for file in sorted(path.glob("*.json"), key=lambda p: (p.name.casefold(), p.name)):
        if not _FILENAME.fullmatch(file.name):
            raise ValueError(f"Invalid catalog filename: {file}")
        if file.name.casefold() in seen:
            raise ValueError(f"Catalog filename collision: {file}")
        seen.add(file.name.casefold())
        result.extend(validate_model_file(file.name, _records(file)))
    return result


def read_model_records(
    source: Union[str, List[Dict[str, Any]]], module_file: str
) -> List[Dict[str, Any]]:
    if isinstance(source, list):
        return source
    return load_model_catalog(Path(module_file).resolve().parent / source)


def split_model_catalog(source: Union[str, Path], destination: Union[str, Path]):
    """Convert an aggregate catalog to a new directory."""
    records = load_model_catalog(source)
    grouped: DefaultDict[str, List[Dict[str, Any]]] = defaultdict(list)
    case_names: Dict[str, str] = {}
    for record in records:
        name = _model_name(record) + ".json"
        if case_names.setdefault(name.casefold(), name) != name:
            raise ValueError(f"Catalog filename collision: {name}")
        grouped[name].append(record)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    for name, rows in grouped.items():
        (destination / name).write_text(
            json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


def _catalog_validator(model_type: str):
    if model_type not in MODEL_KINDS:
        raise ValueError(f"Unknown model type: {model_type!r}")
    # Only authoring/CI validation needs jsonschema. Runtime loading and
    # split/export remain dependency-free and retain their existing behavior.
    try:
        from jsonschema import Draft202012Validator
        from referencing import Registry, Resource
    except ImportError as exc:
        raise ValueError(
            'Schema validation requires: pip install "jsonschema>=4.18,<5"'
        ) from exc

    schema_dir = Path(__file__).resolve().parent / "model" / "schemas"
    resources = []
    for schema_path in sorted(schema_dir.glob("*.schema.json")):
        schema = _read_json(schema_path)
        Draft202012Validator.check_schema(schema)
        resources.append((schema_path.as_uri(), Resource.from_contents(schema)))
    # Resolve only bundled resources; never fetch schemas over the network.
    registry = Registry().with_resources(resources)
    schema_uri = (schema_dir / f"{model_type}.schema.json").as_uri()
    return Draft202012Validator({"$ref": schema_uri}, registry=registry)


def validate_model_catalog(
    path: Union[str, Path], model_type: str, *, allow_empty: bool = False
) -> None:
    """Validate raw built-in records, including their nested source metadata."""
    validator = _catalog_validator(model_type)
    path = Path(path)
    if allow_empty and not path.is_symlink():
        if not path.exists() or (path.is_dir() and not any(path.glob("*.json"))):
            return
    # Keep the existing name/path rules in one place. Schema errors below also
    # retain the originating filename, rather than an aggregate record index.
    records = load_model_catalog(path)
    if not records:
        raise ValueError(f"Empty model catalog: {path}")
    files = (
        sorted(path.glob("*.json"), key=lambda p: (p.name.casefold(), p.name))
        if path.is_dir()
        else [path]
    )
    for file in files:
        errors = []
        for error in validator.iter_errors(_records(file)):
            # RFC 6901 JSON Pointer, relative to this file's root array.
            pointer = "/".join(
                str(part).replace("~", "~0").replace("/", "~1")
                for part in error.absolute_path
            )
            errors.append(f"{file}#/{pointer}: {error.message}")
        if errors:
            raise ValueError("\n".join(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("split", "export", "validate"))
    parser.add_argument("source", nargs="?", type=Path)
    parser.add_argument("destination", nargs="?", type=Path)
    parser.add_argument("--model-type", choices=MODEL_KINDS)
    parser.add_argument(
        "--all",
        action="store_true",
        help="Validate all bundled catalogs against schemas",
    )
    args = parser.parse_args()
    if args.command != "validate" and (args.all or args.model_type):
        parser.error("--all/--model-type require the validate command")
    if args.all and (args.source or args.destination or args.model_type):
        parser.error("--all cannot be combined with paths or --model-type")
    if not args.all and args.source is None:
        parser.error("source is required unless using validate --all")
    if args.command == "validate":
        if args.destination:
            parser.error("validate does not accept a destination")
        try:
            if args.all:
                for kind in MODEL_KINDS:
                    validate_model_catalog(
                        Path(__file__).resolve().parent
                        / "model"
                        / model_package_name(kind)
                        / "models",
                        kind,
                        allow_empty=kind == "3d",
                    )
            elif args.model_type:
                validate_model_catalog(args.source, args.model_type)
            else:
                load_model_catalog(args.source)
        except ValueError as exc:
            parser.exit(1, f"{exc}\n")
    elif args.destination is None:
        parser.error("split/export requires a destination")
    elif args.command == "split":
        split_model_catalog(args.source, args.destination)
    else:
        data = load_model_catalog(args.source)
        with args.destination.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")


if __name__ == "__main__":
    main()
