"""Registries for backbones, heads, and adapters.

Why: lets every component register itself with a string key. Configs reference
components by name; the factory looks them up. No central if/elif chain.

Usage
-----
    @register_head("anchored_multimodal")
    class AnchoredMultimodalHead(nn.Module): ...

Then in a YAML config:
    head:
      name: anchored_multimodal
      kwargs: { K: 6, T: 64, out_dim: 2 }
"""
from __future__ import annotations
from typing import Callable, TypeVar


T = TypeVar("T")
BACKBONES: dict[str, type] = {}
HEADS: dict[str, type] = {}
ADAPTERS: dict[str, type] = {}


def _register(table: dict[str, type], key: str) -> Callable[[type[T]], type[T]]:
    def deco(cls: type[T]) -> type[T]:
        if key in table:
            raise ValueError(f"duplicate registration for {key!r} (existing: {table[key]!r})")
        table[key] = cls
        return cls
    return deco


def register_backbone(key: str):
    """@register_backbone('nwm_vitg') on a Backbone implementation."""
    return _register(BACKBONES, key)


def register_head(key: str):
    """@register_head('anchored_multimodal') on a Head implementation."""
    return _register(HEADS, key)


def register_adapter(key: str):
    """@register_adapter('alpamayo_r1') on a Model adapter for an external model."""
    return _register(ADAPTERS, key)
