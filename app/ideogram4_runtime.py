from __future__ import annotations

import gc
import json
import os
import random
import subprocess
import sys
import threading
import time
import traceback
import warnings
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
WORK_DIR = ROOT / "ui_work"
HF_HOME = ROOT / "hf_home"
HF_CACHE = ROOT / "hf_cache"
HF_XET_CACHE = ROOT / "hf_xet_cache"

DEFAULT_QUANTIZATION = "fp8"
DEFAULT_SAMPLER_PRESET = "V4_TURBO_12"
QUANTIZATION_REPOS = {
  "nf4": "ideogram-ai/ideogram-4-nf4",
  "fp8": "ideogram-ai/ideogram-4-fp8",
}
SECRET_FLAGS = {"--magic-prompt-key", "--hive-text-key", "--hive-visual-key"}
SUBPROCESS_FLAG_VALUES = {"1", "true", "yes", "on"}

_PIPELINE_LOCK = threading.Lock()
_PIPELINE: Any | None = None
_PIPELINE_KEY: tuple[str, str] | None = None


def _text(value: object) -> str:
  return value.strip() if isinstance(value, str) else ""


def _nearest_multiple(value: int, multiple: int) -> int:
  lower = (value // multiple) * multiple
  upper = lower + multiple
  if value - lower < upper - value:
    return max(multiple, lower)
  return upper


def _configure_process_env(hf_token: str | None = None) -> None:
  os.environ["PYTHONIOENCODING"] = "utf-8"
  os.environ["PYTHONUTF8"] = "1"
  os.environ["HF_HOME"] = str(HF_HOME)
  os.environ["HF_HUB_CACHE"] = str(HF_CACHE)
  os.environ["TRANSFORMERS_CACHE"] = str(HF_CACHE)
  os.environ["HF_XET_CACHE"] = str(HF_XET_CACHE)
  os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

  hf_token = _text(hf_token)
  if hf_token:
    os.environ["HF_TOKEN"] = hf_token


def _env(hf_token: str | None = None) -> dict[str, str]:
  _configure_process_env(hf_token)
  return os.environ.copy()


def _cuda_available() -> bool:
  try:
    import torch

    return bool(torch.cuda.is_available())
  except Exception:
    return False


def _resolve_device(device: str) -> str:
  if device != "auto":
    return device

  try:
    import torch

    if torch.cuda.is_available():
      return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
      return "mps"
  except Exception:
    pass
  return "cpu"


def _configure_torch_runtime(device: str) -> None:
  try:
    import torch

    torch.set_grad_enabled(False)
    if hasattr(torch, "set_float32_matmul_precision"):
      torch.set_float32_matmul_precision("high")
    if device == "cuda":
      torch.backends.cuda.matmul.allow_tf32 = True
      torch.backends.cudnn.allow_tf32 = True
  except Exception:
    pass


def _use_subprocess_runtime() -> bool:
  return os.environ.get("GGF_SUBPROCESS", "").strip().lower() in SUBPROCESS_FLAG_VALUES


def _clean_name(name: str) -> str:
  cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in name.strip())
  return cleaned or "ideogram4_output.png"


def _run_command(command: list[str], hf_token: str | None) -> tuple[int, str]:
  proc = subprocess.Popen(
    command,
    cwd=ROOT,
    env=_env(hf_token),
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    encoding="utf-8",
    errors="replace",
    bufsize=1,
  )
  lines: list[str] = []
  assert proc.stdout is not None
  for line in proc.stdout:
    lines.append(line)
  return proc.wait(), "".join(lines)


def _redact_command(command: list[str]) -> list[str]:
  redacted: list[str] = []
  redact_next = False
  for value in command:
    if redact_next:
      redacted.append("<redacted>")
      redact_next = False
      continue

    redacted.append("<redacted>" if value.startswith("hf_") else value)
    redact_next = value in SECRET_FLAGS
  return redacted


def _format_flags(label: str, flags: list[tuple[str, float]]) -> str:
  lines = [f"{label}:"]
  for name, score in sorted(flags, key=lambda x: -x[1]):
    lines.append(f"  {name}: {score:.3f}")
  return "\n".join(lines)


def _build_command(
  prompt: str,
  output_path: Path,
  width: int,
  height: int,
  sampler_preset: str,
  seed: int,
  device: str,
  quantization: str,
  use_magic_prompt: bool,
  magic_prompt_key: str,
  hive_text_key: str,
  hive_visual_key: str,
  warn_on_caption_issues: bool,
) -> list[str]:
  command = [
    sys.executable,
    str(ROOT / "run_inference.py"),
    "--prompt",
    prompt,
    "--output",
    str(output_path),
    "--height",
    str(int(height)),
    "--width",
    str(int(width)),
    "--sampler-preset",
    sampler_preset,
    "--seed",
    str(int(seed)),
    "--quantization",
    quantization,
  ]

  if device != "auto":
    command.extend(["--device", device])

  command.append("--magic-prompt" if use_magic_prompt else "--no-magic-prompt")

  if magic_prompt_key:
    command.extend(["--magic-prompt-key", magic_prompt_key])
  if hive_text_key:
    command.extend(["--hive-text-key", hive_text_key])
  if hive_visual_key:
    command.extend(["--hive-visual-key", hive_visual_key])
  if warn_on_caption_issues:
    command.append("--warn-on-caption-issues")

  return command


def _drop_cached_pipeline() -> None:
  global _PIPELINE, _PIPELINE_KEY

  _PIPELINE = None
  _PIPELINE_KEY = None
  gc.collect()
  try:
    import torch

    if torch.cuda.is_available():
      torch.cuda.empty_cache()
  except Exception:
    pass


def _get_cached_pipeline(
  quantization: str,
  device: str,
  hf_token: str | None,
) -> tuple[Any, bool, float]:
  global _PIPELINE, _PIPELINE_KEY

  key = (quantization, device)
  with _PIPELINE_LOCK:
    if _PIPELINE is not None and _PIPELINE_KEY == key:
      return _PIPELINE, False, 0.0

    if _PIPELINE is not None:
      _drop_cached_pipeline()

    _configure_process_env(hf_token)
    _configure_torch_runtime(device)

    import torch
    from ideogram4 import Ideogram4Pipeline, Ideogram4PipelineConfig

    started = time.perf_counter()
    try:
      pipe = Ideogram4Pipeline.from_pretrained(
        config=Ideogram4PipelineConfig(weights_repo=QUANTIZATION_REPOS[quantization]),
        device=device,
        dtype=torch.bfloat16,
      )
      if device == "cuda":
        torch.cuda.synchronize()
    except Exception:
      _drop_cached_pipeline()
      raise
    elapsed = time.perf_counter() - started

    _PIPELINE = pipe
    _PIPELINE_KEY = key
    return pipe, True, elapsed


def status() -> str:
  _configure_process_env()
  lines = [
    f"Ideogram 4 root: {ROOT}",
    f"Outputs: {OUTPUT_DIR}",
    f"HF cache: {HF_CACHE}",
    "Model repo: ideogram-ai/ideogram-4-fp8 (gated)",
    f"Default sampler: {DEFAULT_SAMPLER_PRESET}",
    "App runtime: subprocess per run" if _use_subprocess_runtime() else "App runtime: cached in-process pipeline",
  ]

  if _PIPELINE_KEY is None:
    lines.append("Cached pipeline: not loaded yet")
  else:
    lines.append(f"Cached pipeline: {_PIPELINE_KEY[0]} on {_PIPELINE_KEY[1]}")

  try:
    import torch

    if torch.cuda.is_available():
      lines.append(f"GPU: {torch.cuda.get_device_name(0)} / CUDA {torch.version.cuda}")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
      lines.append("Device: Apple MPS available")
    else:
      lines.append("Device: CPU only")
  except Exception as exc:
    lines.append(f"Torch check: unavailable ({exc})")

  try:
    try:
      from huggingface_hub import get_token
    except ImportError:
      from huggingface_hub import HfFolder

      token = HfFolder.get_token()
    else:
      token = get_token()
    lines.append("HF token: found" if token else "HF token: not found in local HF home")
  except Exception as exc:
    lines.append(f"HF token check: unavailable ({exc})")

  lines.append("Access: accept the Hugging Face gate before first generation.")
  return "\n".join(lines)


def build_json_prompt(
  subject: str | None,
  scene: str | None,
  style: str | None,
  text_element: str | None,
  palette: str | None,
  composition: str | None,
) -> str:
  subject = _text(subject)
  scene = _text(scene)
  style = _text(style)
  text_element = _text(text_element)
  composition = _text(composition)
  colours = [item.strip() for item in _text(palette).split(",") if item.strip()]
  data = {
    "prompt_type": "ideogram4_structured_caption",
    "subject": subject or "A refined poster design",
    "scene": scene or "A clean studio composition with strong visual hierarchy",
    "style": {
      "description": style or "polished editorial design, crisp details, balanced lighting",
      "colour_palette": colours or ["#0f172a", "#f8fafc", "#ef4444", "#f59e0b"],
    },
    "composition": composition or "centered subject, clear foreground, uncluttered background",
  }
  if text_element:
    data["text_rendering"] = {
      "text": text_element,
      "placement": "prominent and legible",
      "style": "clean typography with accurate spelling",
    }
  return json.dumps(data, indent=2)


def _generate_image_subprocess(
  command: list[str],
  hf_token: str | None,
) -> tuple[int, str]:
  return _run_command(command, hf_token or None)


def _generate_image_cached(
  prompt: str,
  output_path: Path,
  width: int,
  height: int,
  sampler_preset: str,
  seed: int,
  device: str,
  quantization: str,
  use_magic_prompt: bool,
  magic_prompt_key: str,
  hf_token: str,
  hive_text_key: str,
  hive_visual_key: str,
  warn_on_caption_issues: bool,
) -> tuple[int, str]:
  _configure_process_env(hf_token)
  _configure_torch_runtime(device)

  import torch
  from ideogram4 import (
    DEFAULT_MAGIC_PROMPT,
    MAGIC_PROMPTS,
    PRESETS,
    aspect_ratio_from_size,
    moderate_image,
    moderate_prompt,
  )

  lines = ["Runtime: cached in-process pipeline"]

  if hive_text_key:
    flags = moderate_prompt(prompt, hive_text_key)
    if flags:
      return 2, _format_flags("Prompt rejected by Hive text moderation", flags)
  else:
    lines.append(
      "WARNING: no Hive text moderation key configured -- prompt safety screening is DISABLED."
    )

  expanded_prompt = prompt
  if use_magic_prompt:
    aspect_ratio = aspect_ratio_from_size(width, height)
    magic = MAGIC_PROMPTS[DEFAULT_MAGIC_PROMPT](api_key=magic_prompt_key)  # type: ignore[call-arg]
    lines.append(f"Magic prompt ({DEFAULT_MAGIC_PROMPT}): expanding prompt for {aspect_ratio}...")
    expanded_prompt = magic.expand(prompt, aspect_ratio=aspect_ratio)
    lines.append(f"Expanded caption:\n{expanded_prompt}")

  preset = PRESETS[sampler_preset]

  pipe, loaded, load_time = _get_cached_pipeline(quantization, device, hf_token)
  if loaded:
    lines.append(
      f"Loaded Ideogram 4 ({quantization}) on {device} in {load_time:.1f}s."
    )
  else:
    lines.append(f"Reusing cached Ideogram 4 ({quantization}) pipeline on {device}.")

  generating = time.perf_counter()
  lines.append(f"Generating {width}x{height} image with {sampler_preset}...")
  with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    with torch.inference_mode():
      images = pipe(
        expanded_prompt,
        height=height,
        width=width,
        num_steps=preset.num_steps,
        guidance_schedule=preset.guidance_schedule,
        mu=preset.mu,
        std=preset.std,
        seed=seed,
        raise_on_caption_issues=not warn_on_caption_issues,
      )
  if device == "cuda":
    torch.cuda.synchronize()
  lines.append(f"Generated image in {time.perf_counter() - generating:.1f}s.")

  for warning in caught:
    lines.append(f"WARNING: {warning.message}")

  if hive_visual_key:
    flags = moderate_image(images[0], hive_visual_key)
    if flags:
      return 2, "\n".join(
        lines + [_format_flags("Generated image rejected by Hive visual moderation", flags)]
      )
  else:
    lines.append(
      "WARNING: no Hive visual moderation key configured -- output safety screening is DISABLED."
    )

  images[0].save(output_path)
  lines.append(f"Saved {output_path}")
  return 0, "\n".join(lines)


def generate_image(
  prompt: str | None,
  output_name: str | None,
  width: int,
  height: int,
  sampler_preset: str,
  seed: int,
  device: str,
  quantization: str,
  use_magic_prompt: bool,
  magic_prompt_key: str | None,
  hf_token: str | None,
  hive_text_key: str | None,
  hive_visual_key: str | None,
  warn_on_caption_issues: bool,
) -> tuple[str | None, str]:
  prompt = _text(prompt)
  output_name = _text(output_name)
  sampler_preset = _text(sampler_preset) or DEFAULT_SAMPLER_PRESET
  device = _text(device) or "auto"
  quantization = _text(quantization) or DEFAULT_QUANTIZATION
  magic_prompt_key = _text(magic_prompt_key)
  hf_token = _text(hf_token)
  hive_text_key = _text(hive_text_key)
  hive_visual_key = _text(hive_visual_key)

  if not prompt:
    return None, "Enter a prompt or build a JSON prompt first."

  if use_magic_prompt and not magic_prompt_key:
    return None, "Magic prompt is enabled, but no Ideogram/OpenRouter API key was provided."

  requested_width = int(width)
  requested_height = int(height)
  width = _nearest_multiple(requested_width, 16)
  height = _nearest_multiple(requested_height, 16)
  size_note = ""
  if width != requested_width or height != requested_height:
    size_note = f"[NOTE] Adjusted size from {requested_width}x{requested_height} to {width}x{height}."

  resolved_device = _resolve_device(device)

  OUTPUT_DIR.mkdir(exist_ok=True)
  WORK_DIR.mkdir(exist_ok=True)
  HF_HOME.mkdir(exist_ok=True)
  HF_CACHE.mkdir(exist_ok=True)
  HF_XET_CACHE.mkdir(exist_ok=True)

  if seed < 0:
    seed = random.randint(0, 2**31 - 1)

  if not output_name:
    output_name = f"ideogram4_{time.strftime('%Y%m%d_%H%M%S')}.png"
  if not Path(output_name).suffix:
    output_name += ".png"

  output_path = OUTPUT_DIR / _clean_name(output_name)
  command = _build_command(
    prompt,
    output_path,
    width,
    height,
    sampler_preset,
    seed,
    resolved_device,
    quantization,
    use_magic_prompt,
    magic_prompt_key,
    hive_text_key,
    hive_visual_key,
    warn_on_caption_issues,
  )

  redacted = _redact_command(command)
  header = "> " + " ".join(redacted)
  if size_note:
    header = f"{header}\n{size_note}"

  try:
    if _use_subprocess_runtime():
      code, log = _generate_image_subprocess(command, hf_token or None)
    else:
      code, log = _generate_image_cached(
        prompt,
        output_path,
        width,
        height,
        sampler_preset,
        seed,
        resolved_device,
        quantization,
        use_magic_prompt,
        magic_prompt_key,
        hf_token,
        hive_text_key,
        hive_visual_key,
        warn_on_caption_issues,
      )
  except Exception:
    return None, f"{header}\n\n{traceback.format_exc()}\n[FAILED] Generation crashed."

  if code != 0:
    return None, f"{header}\n\n{log}\n[FAILED] Exit code {code}"
  if not output_path.exists():
    return None, f"{header}\n\n{log}\n[FAILED] Command completed but output was not created."

  return str(output_path), f"{header}\n\n{log}\n[DONE] Wrote {output_path}"
