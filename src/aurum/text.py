"""Construcción del texto que se codifica. Cada modo es una decisión experimental versionada."""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Any, Mapping

from .data import clean_value

TEXT_MODES = ("raw_text", "title_meta", "title_meta_desc", "full_clean")
FULL_CLEAN_MAX_CHARS = 1000
DESC_MAX_CHARS = 400

_TAG = re.compile(r"<[^>]+>")
_SPACES = re.compile(r"\s+")
_EMPTY_FIELD = re.compile(r"\b(Marca|Color|Características|Descripción):\s*\.\s*", re.IGNORECASE)
_SELLER_SUFFIX = re.compile(r"\s+-\s+distribuido por\s+.+$", re.IGNORECASE)
_REVISION_SUFFIX = re.compile(r"\s+-\s+ficha revisada$", re.IGNORECASE)


def _strip_symbols(text: str) -> str:
    """Quita emojis y símbolos decorativos conservando letras, números y puntuación."""
    return "".join(ch for ch in text if unicodedata.category(ch)[0] != "S" or ch in "%€$+/°")


def clean_text(text: str | None) -> str:
    if not text:
        return ""
    text = html.unescape(text)
    text = _TAG.sub(" ", text)
    text = _strip_symbols(text)
    text = _EMPTY_FIELD.sub("", text)
    return _SPACES.sub(" ", text).strip()


def strip_seller_suffix(title: str | None) -> str:
    """Las altas de vendedores llegan con '- distribuido por X'; no describe el producto."""
    return _SELLER_SUFFIX.sub("", title or "").strip()


def _field(value: Any) -> str | None:
    value = clean_value(value)
    return None if value is None else (str(value).strip() or None)


def _description_part(text: str | None) -> str:
    """Parte del campo text posterior a 'Características:' (sin repetir título/marca/color)."""
    cleaned = clean_text(text)
    match = re.search(r"(Características|Descripción):", cleaned)
    return cleaned[match.start():] if match else ""


def title_meta(row: Mapping[str, Any]) -> str:
    title = _field(row.get("title")) or ""
    parts = [title.rstrip(".")]
    if brand := _field(row.get("brand")):
        parts.append(f"Marca: {brand}")
    if color := _field(row.get("color")):
        parts.append(f"Color: {color}")
    return ". ".join(parts)


def build_text(row: Mapping[str, Any], mode: str) -> str:
    """Devuelve el texto a codificar. Los campos ausentes se omiten, nunca se escribe 'nan'."""
    if mode == "raw_text":
        return _field(row.get("text")) or title_meta(row)
    if mode == "title_meta":
        return title_meta(row)
    if mode == "title_meta_desc":
        desc = _description_part(row.get("text"))[:DESC_MAX_CHARS]
        return f"{title_meta(row)}. {desc}".strip(" .") if desc else title_meta(row)
    if mode == "full_clean":
        body = clean_text(row.get("text")) or title_meta(row)
        return body[:FULL_CLEAN_MAX_CHARS]
    raise ValueError(f"Modo de texto desconocido: {mode!r}; válidos: {TEXT_MODES}")
