# Ideogram 4 FP8 Standalone

This folder is a standalone Windows Gradio wrapper around the official Ideogram 4 inference repo.

## Launch

From `D:\apps2review\ideogram`:

```bat
Install-Ideogram4.bat
run.bat
```

The app opens at `http://127.0.0.1:7868`.

## Model Access

The target model is gated:

`https://huggingface.co/ideogram-ai/ideogram-4-fp8`

Before first generation:

1. Accept the Hugging Face model gate.
2. Run `hf auth login` from the installer, or paste a Hugging Face token into the UI.

## Storage

Local paths:

- App: `D:\apps2review\ideogram\ideogram`
- Virtual environment: `D:\apps2review\ideogram\ideogram\.venv`
- Outputs: `D:\apps2review\ideogram\ideogram\outputs`
- Hugging Face cache: `D:\apps2review\ideogram\ideogram\hf_cache`

## Notes

- `fp8` is the default quantization because this app targets `ideogram-ai/ideogram-4-fp8`.
- `V4_TURBO_12` is the default sampler to keep local runs responsive.
- The Gradio app keeps the pipeline loaded after the first generation, so later runs avoid the full model reload.
- `nf4` is exposed as an option for CUDA systems, but it uses the separate `ideogram-ai/ideogram-4-nf4` gated repo.
- Magic prompt expansion is off by default so structured JSON prompts can run without an Ideogram/OpenRouter API key.
- Hive moderation keys are optional fields in the UI. If omitted, the official script warns that prompt and output safety screening are disabled.

## Remove

Close the app, then delete `D:\apps2review\ideogram\ideogram`.
