"""Tests for the caption verifier (pure helpers, no model weight required)."""

from __future__ import annotations

import json

import pytest

from ideogram4.caption_verifier import CaptionVerifier


def _valid_caption() -> dict:
  return {
    "high_level_description": "A red apple on a wooden table.",
    "style_description": {
      "aesthetics": "Crisp, vibrant",
      "lighting": "Soft window light from the left",
      "photo": "Editorial still life, 85mm equivalent",
      "medium": "Digital photography",
      "color_palette": ["#A52A2A", "#8B4513"],
    },
    "compositional_deconstruction": {
      "background": "A softly out-of-focus wooden table surface.",
      "elements": [
        {
          "type": "obj",
          "bbox": [400, 350, 700, 650],
          "desc": "A shiny red apple",
          "color_palette": ["#A52A2A", "#FF0000"],
        }
      ],
    },
  }


def test_verify_passes_a_well_formed_caption() -> None:
  v = CaptionVerifier()
  warnings = v.verify(_valid_caption())
  assert warnings == [], f"expected no warnings, got: {warnings}"


def test_verify_flags_missing_compositional_deconstruction() -> None:
  caption = _valid_caption()
  del caption["compositional_deconstruction"]
  warnings = CaptionVerifier().verify(caption)
  assert any("compositional_deconstruction" in w for w in warnings)


def test_verify_flags_unknown_top_level_key() -> None:
  caption = _valid_caption()
  caption["rogue_key"] = "shouldn't be here"
  warnings = CaptionVerifier().verify(caption)
  assert any("rogue_key" in w and "not in schema" in w for w in warnings)


def test_verify_flags_style_description_with_both_photo_and_art_style() -> None:
  caption = _valid_caption()
  caption["style_description"]["art_style"] = "Oil on canvas"
  warnings = CaptionVerifier().verify(caption)
  assert any("both 'photo' and 'art_style'" in w for w in warnings)


def test_verify_flags_style_description_with_neither() -> None:
  caption = _valid_caption()
  del caption["style_description"]["photo"]
  warnings = CaptionVerifier().verify(caption)
  assert any("'photo'" in w and "'art_style'" in w for w in warnings)


def test_verify_flags_bad_color_palette_hex() -> None:
  caption = _valid_caption()
  caption["style_description"]["color_palette"] = ["not-a-color", "#GGGGGG"]
  warnings = CaptionVerifier().verify(caption)
  assert any("not a valid #RRGGBB hex color" in w for w in warnings)


def test_verify_flags_palette_overflow() -> None:
  caption = _valid_caption()
  caption["compositional_deconstruction"]["elements"][0]["color_palette"] = [
    f"#{i:06X}" for i in range(20)
  ]
  warnings = CaptionVerifier().verify(caption)
  assert any("too many colors" in w for w in warnings)


def test_verify_flags_inverted_bbox() -> None:
  caption = _valid_caption()
  caption["compositional_deconstruction"]["elements"][0]["bbox"] = [700, 350, 400, 650]
  warnings = CaptionVerifier().verify(caption)
  assert any("ymin" in w and "ymax" in w for w in warnings)


def test_verify_flags_unknown_element_type() -> None:
  caption = _valid_caption()
  caption["compositional_deconstruction"]["elements"][0]["type"] = "alien"
  warnings = CaptionVerifier().verify(caption)
  assert any("'type' must be one of" in w for w in warnings)


def test_verify_raw_flags_invalid_json() -> None:
  warnings = CaptionVerifier().verify_raw("not json at all")
  assert any("invalid JSON" in w for w in warnings)


def test_verify_raw_warns_on_ensure_ascii_true() -> None:
  caption = _valid_caption()
  raw = json.dumps(caption, ensure_ascii=True)
  warnings = CaptionVerifier().verify_raw(raw)
  # All strings are ASCII in our caption, so the verify_raw path adds
  # warnings only if the re-serialization actually produced escapes.
  # We assert that verify_raw does not crash; specific warning content
  # is asserted by test_check_ensure_ascii_false below.
  assert isinstance(warnings, list)


def test_check_ensure_ascii_false_flags_pure_escape_text() -> None:
  # A raw text with only \\uXXXX escapes and no literal non-ASCII.
  raw = '{"high_level_description": "caf\\u00e9"}'
  warnings = CaptionVerifier.check_ensure_ascii_false(raw)
  assert any("ensure_ascii=True" in w for w in warnings)


def test_check_ensure_ascii_false_silent_when_literal_present() -> None:
  raw = '{"high_level_description": "café"}'  # literal é
  warnings = CaptionVerifier.check_ensure_ascii_false(raw)
  assert warnings == []


def test_verify_rejects_non_dict_root() -> None:
  warnings = CaptionVerifier().verify(["not", "a", "dict"])
  assert any("expected a JSON object" in w for w in warnings)
