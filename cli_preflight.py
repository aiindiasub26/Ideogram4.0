"""Magic-prompt pre-flight check, isolated so it can be tested without torch
or the ideogram4 model code.

Lives at the repo root (next to run_inference.py) so the helper is
importable by both the CLI and the tests.
"""

from __future__ import annotations

import argparse
import os


def _resolve_magic_prompt_key(explicit: str | None) -> str | None:
  """Resolve the magic-prompt API key.

  Precedence:
    1. ``explicit`` (the ``--magic-prompt-key`` value).
    2. ``$MAGIC_PROMPT_API_KEY``.
    3. ``$IDEOGRAM_API_KEY``.
  Returns the first non-empty match, or None if all are missing.
  """
  if explicit:
    return explicit
  env_key = os.environ.get("MAGIC_PROMPT_API_KEY")
  if env_key:
    return env_key
  return os.environ.get("IDEOGRAM_API_KEY") or None


def check_magic_prompt_key(args: argparse.Namespace) -> bool:
  """Return True if the pre-flight check passes.

  The pre-flight check requires that either ``--magic-prompt`` is disabled
  or that an API key is resolvable (via ``--magic-prompt-key`` or the
  ``MAGIC_PROMPT_API_KEY`` / ``IDEOGRAM_API_KEY`` environment variables).

  When the check fails the caller is expected to call ``parser.error(...)``
  with a user-facing message, so this function is side-effect-free.
  """
  if not getattr(args, "magic_prompt", False):
    return True
  return _resolve_magic_prompt_key(getattr(args, "magic_prompt_key", None)) is not None
