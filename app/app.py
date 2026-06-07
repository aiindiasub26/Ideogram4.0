from __future__ import annotations

import argparse
import os
from pathlib import Path

import gradio as gr

from ideogram4_runtime import (
  DEFAULT_QUANTIZATION,
  DEFAULT_SAMPLER_PRESET,
  build_json_prompt,
  generate_image,
  status,
)


ROOT = Path(__file__).resolve().parents[1]

CSS = """
:root {
    --ggf-ink: #14120f;
    --ggf-paper: #fff9ed;
    --ggf-cream: #f4ead7;
    --ggf-red: #d83b2a;
    --ggf-blue: #174c62;
    --ggf-gold: #d99b2b;
    --ggf-line: #d8d0c3;
    --ggf-muted: #665f52;
}
body, .gradio-container {
    background:
        linear-gradient(135deg, rgba(216, 59, 42, 0.07), transparent 34%),
        linear-gradient(315deg, rgba(23, 76, 98, 0.12), transparent 42%),
        #fbf6eb !important;
    color: var(--ggf-ink);
    font-family: "Segoe UI", Arial, sans-serif;
}
.gradio-container {
    max-width: 1280px !important;
}
.brand-hero {
    border: 1px solid rgba(20, 18, 15, 0.12);
    border-radius: 8px;
    padding: 26px 30px;
    background:
        linear-gradient(120deg, rgba(20, 18, 15, 0.95), rgba(23, 76, 98, 0.9)),
        repeating-linear-gradient(90deg, rgba(255,255,255,0.07) 0, rgba(255,255,255,0.07) 1px, transparent 1px, transparent 18px);
    color: #fff8ec;
    box-shadow: 0 18px 44px rgba(20, 18, 15, 0.16);
}
.brand-lockup {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 12px;
}
.brand-badge {
    display: inline-flex;
    width: 44px;
    height: 44px;
    align-items: center;
    justify-content: center;
    border-radius: 8px;
    background: var(--ggf-red);
    color: #fff8ec;
    font-weight: 900;
    box-shadow: inset 0 -4px 0 rgba(0, 0, 0, 0.18);
}
.brand-kicker {
    color: #f5c35d;
    font-weight: 800;
    margin: 0;
}
.brand-hero h1 {
    margin: 0;
    font-size: 40px;
    line-height: 1.02;
    color: #fff8ec !important;
}
.brand-copy {
    max-width: 880px;
    color: #f4ead7;
    font-size: 16px;
    margin: 14px 0 12px;
}
.brand-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 14px;
}
.brand-chip {
    border: 1px solid rgba(255, 248, 236, 0.22);
    border-radius: 999px;
    padding: 6px 10px;
    color: #fff8ec;
    background: rgba(255, 248, 236, 0.08);
    font-size: 13px;
}
.panel {
    border: 1px solid var(--ggf-line);
    border-radius: 8px;
    padding: 16px;
    background: rgba(255, 252, 245, 0.9);
}
.run-button button, .run-button, button.primary, .gradio-button.primary {
    background: linear-gradient(180deg, #e24a38, var(--ggf-red)) !important;
    border-color: #b92f22 !important;
    color: #fff8ec !important;
    font-weight: 900 !important;
    box-shadow: 0 12px 22px rgba(216, 59, 42, 0.22) !important;
}
.utility-button button, .utility-button {
    border: 1px solid #cfc3af !important;
    background: #fffaf0 !important;
    color: var(--ggf-ink) !important;
    font-weight: 800 !important;
}
.status-box textarea, .prompt-box textarea {
    font-family: Consolas, monospace !important;
    font-size: 12px !important;
}
"""


def _env_flag(name: str, default: bool) -> bool:
  value = os.environ.get(name)
  if value is None:
    return default
  return value.strip().lower() in {"1", "true", "yes", "on"}


def build_app() -> gr.Blocks:
  with gr.Blocks(title="GGF Ideogram 4 FP8", analytics_enabled=False) as app:
    gr.HTML(
      "<div class='brand-hero'>"
      "<div class='brand-lockup'><div class='brand-badge'>GGF</div>"
      "<p class='brand-kicker'>GET GOING FAST</p></div>"
      "<h1>Ideogram 4 FP8 Studio</h1>"
      "<p class='brand-copy'>Standalone local text-to-image generation for Ideogram 4 fp8. "
      "Compose structured prompts, generate locally, and save outputs.</p>"
      "<div class='brand-chips'>"
      "<span class='brand-chip'>Gated Hugging Face model</span>"
      "<span class='brand-chip'>FP8 quantization</span>"
      "<span class='brand-chip'>Structured JSON prompts</span>"
      "<span class='brand-chip'>Local output folder</span>"
      "</div>"
      "</div>"
    )

    with gr.Row():
      with gr.Column(scale=7):
        with gr.Tab("Generate"):
          with gr.Group(elem_classes=["panel"]):
            prompt = gr.Textbox(
              label="Prompt",
              lines=12,
              elem_classes=["prompt-box"],
              value='{"subject":"A premium travel poster for DENVER","scene":"snowy mountains behind a modern city skyline","style":{"description":"bold editorial poster, crisp typography, warm sunset light","colour_palette":["#174c62","#fff9ed","#d83b2a","#d99b2b"]},"text_rendering":{"text":"DENVER","placement":"large centered headline","style":"accurate block lettering"},"composition":"vertical poster with strong foreground-to-background depth"}',
            )
            output_name = gr.Textbox(label="Output filename", value="ideogram4_output.png")
            with gr.Row():
              width = gr.Slider(256, 2048, value=1024, step=16, label="Width")
              height = gr.Slider(256, 2048, value=1024, step=16, label="Height")
            with gr.Row():
              sampler = gr.Dropdown(
                choices=["V4_QUALITY_48", "V4_DEFAULT_20", "V4_TURBO_12"],
                value=DEFAULT_SAMPLER_PRESET,
                label="Sampler",
              )
              seed = gr.Number(label="Seed (-1 random)", value=0, precision=0)
            with gr.Row():
              device = gr.Dropdown(choices=["auto", "cuda", "cpu", "mps"], value="auto", label="Device")
              quantization = gr.Dropdown(choices=["fp8", "nf4"], value=DEFAULT_QUANTIZATION, label="Quantization")
            with gr.Accordion("Access and safety keys", open=False):
              hf_token = gr.Textbox(label="Hugging Face token", type="password")
              use_magic = gr.Checkbox(label="Use magic prompt expansion", value=False)
              magic_key = gr.Textbox(label="Ideogram/OpenRouter magic prompt key", type="password")
              hive_text = gr.Textbox(label="Hive text moderation key", type="password")
              hive_visual = gr.Textbox(label="Hive visual moderation key", type="password")
              warn_caption = gr.Checkbox(label="Warn on caption issues", value=True)
            run = gr.Button("Generate Image", variant="primary", size="lg", elem_classes=["run-button"])

        with gr.Tab("Prompt Builder"):
          with gr.Group(elem_classes=["panel"]):
            subject = gr.Textbox(label="Subject", value="A premium product poster for a compact espresso machine")
            scene = gr.Textbox(label="Scene", value="a polished kitchen counter with morning window light")
            style = gr.Textbox(label="Style", value="high-end catalog photography, crisp typography, realistic reflections")
            text_element = gr.Textbox(label="Rendered text", value="MORNING PRESS")
            palette = gr.Textbox(label="Color palette", value="#14120f, #fff9ed, #d83b2a, #d99b2b")
            composition = gr.Textbox(label="Composition", value="product centered, headline above, small supporting label below")
            build = gr.Button("Build JSON Prompt", elem_classes=["utility-button"])

      with gr.Column(scale=5):
        output_image = gr.Image(label="Output", type="filepath", height=520)
        log = gr.Textbox(label="Status / log", value=status(), lines=20, elem_classes=["status-box"])
        refresh = gr.Button("Refresh status", elem_classes=["utility-button"])

    build.click(
      fn=build_json_prompt,
      inputs=[subject, scene, style, text_element, palette, composition],
      outputs=[prompt],
    )
    run.click(
      fn=generate_image,
      inputs=[
        prompt,
        output_name,
        width,
        height,
        sampler,
        seed,
        device,
        quantization,
        use_magic,
        magic_key,
        hf_token,
        hive_text,
        hive_visual,
        warn_caption,
      ],
      outputs=[output_image, log],
    )
    refresh.click(fn=status, inputs=[], outputs=[log])

  return app


def main() -> None:
  parser = argparse.ArgumentParser(description="GGF Ideogram 4 FP8 standalone app")
  parser.add_argument("--host", default=os.environ.get("GGF_HOST", "127.0.0.1"))
  parser.add_argument("--port", type=int, default=int(os.environ.get("GGF_PORT", "7868")))
  args = parser.parse_args()

  ROOT.joinpath("outputs").mkdir(exist_ok=True)
  build_app().queue(default_concurrency_limit=1).launch(
    server_name=args.host,
    server_port=args.port,
    inbrowser=_env_flag("GGF_INBROWSER", True),
    theme=gr.themes.Soft(primary_hue="red", neutral_hue="stone"),
    css=CSS,
  )


if __name__ == "__main__":
  main()
