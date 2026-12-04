"""Declarative model inputs, with no AI-preprocessed Roofline workbook required.

Load minimal YAML files from configs/models/*.yaml. Built-in, independently
validated model definitions remain the defaults when no custom directory exists.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from model_catalog import BUILTIN_MODELS, ModelSpec, Precision


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CUSTOM_DIR = PROJECT_DIR / "configs" / "models"
SUPPORTED_ATTENTION_KINDS = {"mla_dsa", "csa_hca", "kda_dsa", "kda_dense", "gqa"}
GEOMETRY_FIELDS = (
    "hidden_size", "num_layers", "attention_heads", "vocab_size",
)
MOE_FIELDS = (
    "num_moe_layers", "num_dense_layers", "dense_intermediate",
    "expert_count", "experts_per_token", "shared_experts",
    "expert_intermediate", "expert_hidden",
)
OPTIONAL_FIELDS = (
    "q_lora_rank", "kv_lora_rank", "qk_nope_dim", "qk_rope_dim", "value_dim",
    "attention_head_dim", "output_groups", "output_lora_rank", "hc_params",
    "indexer_layers", "indexer_heads", "indexer_dim", "index_topk",
    "csa_layers", "hca_layers", "sliding_window", "csa_ratio", "hca_ratio",
    "kda_layers", "kda_head_dim", "kda_small_projection",
    "kda_recurrent_flops_factor", "kda_short_conv_kernel", "kda_state_bytes",
    "learned_router_layers", "attention_norms_per_layer", "latent_moe", "kv_heads",
)


def load_yaml_document(path: Path) -> dict[str, Any]:
    """Read a model YAML or a standard config.json with the same safe schema path."""
    with path.open("r", encoding="utf-8-sig") as stream:
        document = json.load(stream) if path.suffix.lower() == ".json" else yaml.safe_load(stream)
    if not isinstance(document, dict):
        raise ValueError(f"Expected an object in {path}")
    return document


def require_mapping(document: dict[str, Any], key: str, path: Path) -> dict[str, Any]:
    value = document.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: missing object `{key}`")
    return value


def positive_number(value: Any, field: str, path: Path, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path}: `{field}` must be numeric")
    if value < 0 if allow_zero else value <= 0:
        relation = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{path}: `{field}` must be {relation}")
    return float(value)


def spec_from_document(document: dict[str, Any], path: Path) -> ModelSpec:
    model = require_mapping(document, "model", path)
    geometry = require_mapping(document, "geometry", path)
    moe = require_mapping(document, "moe", path)
    attention = require_mapping(document, "attention", path)
    optional = document.get("optional", {})
    if not isinstance(optional, dict):
        raise ValueError(f"{path}: `optional` must be an object")

    required_strings = ("key", "family", "display_name", "architecture", "role")
    for field in required_strings:
        if not isinstance(model.get(field), str) or not model[field].strip():
            raise ValueError(f"{path}: model.{field} is required")
    key = model["key"].strip()
    if not key.replace("_", "").replace("-", "").isalnum() or key in BUILTIN_MODELS:
        raise ValueError(f"{path}: model.key must be unique and contain only letters, numbers, _ or -")

    for field in GEOMETRY_FIELDS:
        positive_number(geometry.get(field), f"geometry.{field}", path)
    for field in MOE_FIELDS:
        positive_number(moe.get(field), f"moe.{field}", path, allow_zero=field in {"num_moe_layers", "num_dense_layers", "shared_experts", "dense_intermediate"})
    if moe["num_moe_layers"] + moe["num_dense_layers"] != geometry["num_layers"]:
        raise ValueError(f"{path}: num_moe_layers + num_dense_layers must equal num_layers")
    if moe["num_moe_layers"] > 0:
        if moe["expert_count"] < moe["experts_per_token"]:
            raise ValueError(f"{path}: expert_count must be >= experts_per_token")
        if moe["expert_hidden"] <= 0 or moe["expert_intermediate"] <= 0:
            raise ValueError(f"{path}: expert dimensions must be positive for MoE")

    kind = attention.get("kind")
    if kind not in SUPPORTED_ATTENTION_KINDS:
        raise ValueError(f"{path}: unsupported attention.kind={kind!r}; choose {sorted(SUPPORTED_ATTENTION_KINDS)}")
    if kind == "gqa":
        for field in ("kv_heads", "head_dim"):
            positive_number(attention.get(field), f"attention.{field}", path)
        if attention["kv_heads"] > geometry["attention_heads"]:
            raise ValueError(f"{path}: kv_heads cannot exceed attention_heads")
    unknown_optional = set(optional) - set(OPTIONAL_FIELDS)
    if unknown_optional:
        raise ValueError(f"{path}: unknown optional fields: {sorted(unknown_optional)}")
    for field, value in optional.items():
        if field != "latent_moe" and field != "kda_small_projection":
            positive_number(value, f"optional.{field}", path, allow_zero=True)

    precision_doc = document.get("precision", {})
    if not isinstance(precision_doc, dict):
        raise ValueError(f"{path}: precision must be an object")
    precision = Precision(**precision_doc)
    for field, value in asdict(precision).items():
        if value is not None:
            positive_number(value, f"precision.{field}", path)
    notes = document.get("notes", {})
    if not isinstance(notes, dict):
        raise ValueError(f"{path}: notes must be an object")

    return ModelSpec(
        key=key,
        family=model["family"],
        display_name=model["display_name"],
        architecture=model["architecture"],
        role=model["role"],
        source_ids=model.get("source_ids", f"USER_CONFIG:{path.name}"),
        official_config=model.get("official_config", ""),
        hidden_size=int(geometry["hidden_size"]),
        num_layers=int(geometry["num_layers"]),
        attention_heads=int(geometry["attention_heads"]),
        vocab_size=int(geometry["vocab_size"]),
        num_moe_layers=int(moe["num_moe_layers"]),
        num_dense_layers=int(moe["num_dense_layers"]),
        dense_intermediate=int(moe["dense_intermediate"]),
        expert_count=int(moe["expert_count"]),
        experts_per_token=int(moe["experts_per_token"]),
        shared_experts=int(moe["shared_experts"]),
        expert_intermediate=int(moe["expert_intermediate"]),
        expert_hidden=int(moe["expert_hidden"]),
        attention_kind=kind,
        kv_heads=int(attention["kv_heads"]) if kind == "gqa" else 0,
        attention_head_dim=int(attention["head_dim"]) if kind == "gqa" else int(optional.get("attention_head_dim", 0)),
        q_lora_rank=int(optional.get("q_lora_rank", 0)),
        kv_lora_rank=int(optional.get("kv_lora_rank", 0)),
        qk_nope_dim=int(optional.get("qk_nope_dim", 0)),
        qk_rope_dim=int(optional.get("qk_rope_dim", 0)),
        value_dim=int(optional.get("value_dim", 0)),
        output_groups=int(optional.get("output_groups", 1)),
        output_lora_rank=int(optional.get("output_lora_rank", 0)),
        hc_params=int(optional.get("hc_params", 0)),
        indexer_layers=int(optional.get("indexer_layers", 0)),
        indexer_heads=int(optional.get("indexer_heads", 0)),
        indexer_dim=int(optional.get("indexer_dim", 0)),
        index_topk=int(optional.get("index_topk", 0)),
        csa_layers=int(optional.get("csa_layers", 0)),
        hca_layers=int(optional.get("hca_layers", 0)),
        sliding_window=int(optional.get("sliding_window", 0)),
        csa_ratio=int(optional.get("csa_ratio", 4)),
        hca_ratio=int(optional.get("hca_ratio", 128)),
        kda_layers=int(optional.get("kda_layers", 0)),
        kda_head_dim=int(optional.get("kda_head_dim", 0)),
        kda_small_projection=bool(optional.get("kda_small_projection", False)),
        kda_recurrent_flops_factor=float(optional.get("kda_recurrent_flops_factor", 6.0)),
        kda_short_conv_kernel=int(optional.get("kda_short_conv_kernel", 4)),
        kda_state_bytes=float(optional.get("kda_state_bytes", 1.0)),
        learned_router_layers=int(optional.get("learned_router_layers", 0)),
        attention_norms_per_layer=int(optional.get("attention_norms_per_layer", 2)),
        latent_moe=bool(optional.get("latent_moe", False)),
        official_precision_note=notes.get("precision_note", "User-provided storage precision assumptions"),
    )


def precision_from_document(document: dict[str, Any]) -> Precision | None:
    precision_doc = document.get("precision")
    if not isinstance(precision_doc, dict):
        return None
    return Precision(**precision_doc)


def load_model_file(path: Path) -> tuple[ModelSpec, Precision | None]:
    document = load_yaml_document(path)
    spec = spec_from_document(document, path)
    precision = precision_from_document(document)
    if precision is not None:
        for field, value in asdict(precision).items():
            if value is not None:
                positive_number(value, f"precision.{field}", path)
    return spec, precision


def discover_custom_models(directory: Path | None = None) -> tuple[dict[str, ModelSpec], dict[str, Precision], list[str]]:
    directory = directory or DEFAULT_CUSTOM_DIR
    models: dict[str, ModelSpec] = {}
    precisions: dict[str, Precision] = {}
    errors: list[str] = []
    if not directory.exists():
        return models, precisions, errors
    paths = sorted([*directory.glob("*.yaml"), *directory.glob("*.yml")])
    for path in paths:
        try:
            spec, precision = load_model_file(path)
            if spec.key in models:
                raise ValueError(f"Duplicate model key: {spec.key}")
            models[spec.key] = spec
            if precision is not None:
                precisions[spec.key] = precision
        except (OSError, ValueError, TypeError, yaml.YAMLError) as error:
            errors.append(f"{path.name}: {error}")
    return models, precisions, errors
