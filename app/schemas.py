"""Pydantic request schemas for the NSFW classification service."""

from __future__ import annotations

from pydantic import BaseModel


class TextClassifyRequest(BaseModel):
    """Request payload for text NSFW / toxicity classification."""

    text: str


class TextPoolUpdateRequest(BaseModel):
    """Request payload to append new terms to the base64 text pool."""

    category: str
    terms: list[str]
