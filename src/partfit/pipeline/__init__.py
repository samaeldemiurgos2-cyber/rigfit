"""Concept-guided GPU multi-view 3D assembly and contact fitting pipeline."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .common import NvDiffRenderer as NvDiffRenderer
    from .export import PartExportInfo as PartExportInfo
    from .export import export_assembled_glb as export_assembled_glb
    from .export import export_separated_parts as export_separated_parts
    from .export import load_separated_assembly as load_separated_assembly
    from .pipeline import assemble_scene as assemble_scene


def __getattr__(name: str):
    if name == "assemble_scene":
        from . import pipeline as _pipeline

        return _pipeline.assemble_scene
    if name in (
        "PartExportInfo",
        "export_assembled_glb",
        "export_separated_parts",
        "load_separated_assembly",
    ):
        from . import export as _export

        return getattr(_export, name)
    if name == "NvDiffRenderer":
        from .common import NvDiffRenderer

        return NvDiffRenderer
    raise AttributeError(f"module 'partfit.pipeline' has no attribute {name!r}")


__all__ = [
    "NvDiffRenderer",
    "PartExportInfo",
    "assemble_scene",
    "export_assembled_glb",
    "export_separated_parts",
    "load_separated_assembly",
]
