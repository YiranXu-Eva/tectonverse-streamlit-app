"""Runtime access to generated Palette Registry JSON data."""

from __future__ import annotations

from copy import deepcopy
import gzip
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from .schema_validator import RegistryValidationError, validate_palettes


DEFAULT_DATA_DIR = Path(__file__).with_name("data")


class PaletteRegistry:
    """In-memory, validated registry loaded from generated JSON.

    The runtime registry never opens the source Excel workbook.
    """

    def __init__(self, palettes_path: str | Path | None = None):
        self.palettes_path = Path(palettes_path or DEFAULT_DATA_DIR / "palettes.json")
        payload = json.loads(self.palettes_path.read_text(encoding="utf-8"))
        palettes = payload.get("palettes") if isinstance(payload, Mapping) else payload
        # The bundled cpt-city extension is used only with the default registry.
        # Explicit fixture paths keep their original, isolated meaning in tests.
        if palettes_path is None:
            extension = DEFAULT_DATA_DIR / "cpt_city_palettes.json"
            if extension.exists():
                palettes = [*palettes, *json.loads(extension.read_text(encoding="utf-8"))["palettes"]]
            elif extension.with_suffix(".json.gz").exists():
                with gzip.open(extension.with_suffix(".json.gz"), "rt", encoding="utf-8") as source:
                    palettes = [*palettes, *json.load(source)["palettes"]]
        report = validate_palettes(palettes)
        if report.has_errors:
            raise RegistryValidationError(report)
        self.schema_version = payload.get("schema_version", "unknown")
        self.metadata = {
            key: value
            for key, value in payload.items()
            if key != "palettes"
        }
        self._palettes = {
            palette["palette_id"]: deepcopy(palette)
            for palette in palettes
        }

    def get(self, palette_id: str) -> dict[str, Any]:
        """Return one palette by stable id.

        Raises ``KeyError`` when the id is absent.  A defensive copy prevents
        callers from mutating the shared runtime registry.
        """

        try:
            return deepcopy(self._palettes[palette_id])
        except KeyError as exc:
            raise KeyError(f"Unknown palette_id: {palette_id}") from exc

    def list_all(self) -> list[dict[str, Any]]:
        """Return every palette in stable id order."""

        return [
            deepcopy(self._palettes[palette_id])
            for palette_id in sorted(self._palettes)
        ]

    def filter(
        self,
        *,
        palette_type: str | None = None,
        source_type: str | None = None,
        suitable_data: str | None = None,
        recommended_focus: str | None = None,
        variable_tag: str | None = None,
        status: str | None = None,
        palette_ids: Iterable[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Filter palettes using exact, deterministic criteria."""

        allowed_ids = set(palette_ids) if palette_ids is not None else None
        results: list[dict[str, Any]] = []
        for palette in self.list_all():
            if allowed_ids is not None and palette["palette_id"] not in allowed_ids:
                continue
            if palette_type and palette.get("palette_type") != palette_type:
                continue
            if source_type and palette.get("source", {}).get("type") != source_type:
                continue
            if suitable_data and suitable_data not in palette.get("suitable_data", []):
                continue
            if recommended_focus and recommended_focus not in palette.get(
                "recommended_focus", []
            ):
                continue
            if variable_tag and variable_tag not in palette.get("variable_tags", []):
                continue
            if status and palette.get("status") != status:
                continue
            results.append(palette)
        return results

    def __len__(self) -> int:
        return len(self._palettes)

    def __contains__(self, palette_id: object) -> bool:
        return palette_id in self._palettes

