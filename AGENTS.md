# CosyVoice -- AI Agent Onboarding Instructions

## Project Identity
- **Name**: CosyVoice (Fun-CosyVoice 3.0 / CosyVoice 2.0 / CosyVoice 1.0)
- **Type**: Fork of [FunAudioLLM/CosyVoice](https://github.com/FunAudioLLM/CosyVoice) with portable Windows packaging additions (tts_more)
- **Repository**: XucroYuri/CosyVoice (fork)
- **Stack**: Python 3.10+, PyTorch 2.3.1, FastAPI, Gradio 5, ONNX Runtime, DeepSpeed, ModelScope, HuggingFace Transformers, vLLM, Triton TRT-LLM
- **Domain**: LLM-based Text-to-Speech (TTS) -- research/production system for zero-shot multilingual speech synthesis

## Quick Reference (after initial setup)

```bash
conda create -n cosyvoice -y python=3.10
conda activate cosyvoice
pip install -r requirements.txt

# Model download (ModelScope or HuggingFace)
python -c "from modelscope import snapshot_download; snapshot_download('FunAudioLLM/Fun-CosyVoice3-0.5B-2512', local_dir='pretrained_models/Fun-CosyVoice3-0.5B')"

# Run examples
python example.py

# Start Gradio Web UI
python webui.py --port 50000 --model_dir pretrained_models/Fun-CosyVoice3-0.5B

# Training
python cosyvoice/bin/train.py --config conf/cosyvoice3.yaml
```

## Architecture

```
TTS Pipeline: Text -> LLM (token prediction) -> Flow Matching (mel spectrogram) -> HiFiGAN (waveform)

cosyvoice/
  cli/           -- Inference entry points (AutoModel, CosyVoice/CosyVoice2/CosyVoice3 classes, FrontEnd)
  llm/           -- LLM-based token prediction (Transformer decoder + speaker conditioning)
  flow/          -- Flow Matching decoder (mel spectrogram generation, DiT/UNet variants)
  hifigan/       -- HiFiGAN vocoder (mel spectrogram -> audio waveform)
  tokenizer/     -- Speech tokenizer (text -> tokens, token -> speech tokens)
  transformer/   -- Transformer building blocks (encoder, decoder, attention, convolution, embedding)
  dataset/       -- Dataset loading and processing
  utils/         -- Common utilities (file I/O, ONNX export, training helpers, scheduling)
  bin/           -- Training and export scripts
  vllm/          -- vLLM integration for CosyVoice2 accelerated inference

runtime/         -- Production server deployments
  python/fastapi/ -- FastAPI server
  python/grpc/   -- gRPC server/client + protobuf definitions
  triton_trtllm/ -- NVIDIA Triton + TensorRT-LLM deployment

tools/           -- Data preparation tools (embedding extraction, speech token extraction, parquet generation)
examples/        -- Training examples (GRPO, LibriTTS, MagicData)
third_party/     -- Matcha-TTS (submodule, flow matching dependency)
tts_more/        -- Portable Windows packaging (PowerShell launchers, Conda bootstrapper, release tooling)
tests/           -- Portable release gate tests and runtime safety tests
docker/          -- Docker build files
```

## Critical Files Map

| File | Role |
|------|------|
| `cosyvoice/cli/cosyvoice.py` (238 lines) | Main inference API -- `CosyVoice`, `CosyVoice2`, `CosyVoice3`, `AutoModel` factory |
| `cosyvoice/cli/model.py` (450 lines) | Model loading, JIT/TRT optimization, streaming inference orchestration |
| `cosyvoice/cli/frontend.py` (224 lines) | Text frontend processing (tokenizer, speaker embedding via CAM++, speech tokenizer, ttsfrd/WeText) |
| `webui.py` (174 lines) | Gradio Web UI with 4 modes: pretrained voices, 3s fast clone, cross-lingual clone, natural language control |
| `example.py` (112 lines) | Usage examples for CosyVoice 1.0/2.0/3.0 inference |
| `vllm_example.py` | vLLM-accelerated batch inference examples |
| `cosyvoice/llm/llm.py` | LLM backbone for speech token prediction |
| `cosyvoice/flow/flow.py` | Flow Matching core -- ODE-based mel spectrogram generation |
| `cosyvoice/flow/flow_matching.py` | Flow matching training/inference algorithms |
| `cosyvoice/hifigan/hifigan.py` | HiFiGAN vocoder (GAN-based waveform synthesis) |
| `cosyvoice/tokenizer/tokenizer.py` | Speech tokenizer with language/emotion/instruct control tokens |
| `cosyvoice/transformer/decoder.py` | Transformer decoder for autoregressive token generation |
| `cosyvoice/bin/train.py` | Training entry point (Hydra config-based) |
| `cosyvoice/utils/file_utils.py` | I/O utilities (wav loading, ONNX-to-TRT conversion, vLLM export) |
| `runtime/python/fastapi/server.py` | FastAPI production server |
| `runtime/python/grpc/server.py` | gRPC streaming server |
| `runtime/triton_trtllm/` | NVIDIA Triton Inference Server deployment |
| `requirements.txt` | Python dependencies (PyTorch, ONNX Runtime, DeepSpeed, etc.) |
| `tts_more/portable_launcher.py` | Windows portable app launcher |
| `tts_more/portable_operations.py` | Portable packaging operations |

## Model Variants

| Model | Size | Key Feature |
|-------|------|-------------|
| Fun-CosyVoice3-0.5B-2512 | 0.5B | Latest: 9 languages, 18+ dialects, instruction control, bi-streaming |
| CosyVoice2-0.5B | 0.5B | Improved content consistency, vLLM support, GRPO training |
| CosyVoice-300M | 300M | Base zero-shot multilingual model |
| CosyVoice-300M-SFT | 300M | Fine-tuned on specific speakers |
| CosyVoice-300M-Instruct | 300M | Instruction-following (emotion, speed, prosody control) |

## Inference Modes

- **SFT**: Use pretrained speaker voices (list via `cosyvoice.list_available_spks()`)
- **Zero-shot (3s clone)**: Clone voice from 3-30s prompt audio + prompt text
- **Cross-lingual**: Clone voice to speak in another language
- **Instruct**: Natural language control over emotion, dialect, speed, volume
- **Bi-streaming**: Text-in streaming + audio-out streaming (150ms latency)
- **Voice conversion (VC)**: Convert source audio to target speaker timbre

## Development Rules

1. **Python version**: Python 3.10 is the supported version. Conda environment recommended.
2. **Model storage**: Pretrained models go in `pretrained_models/` (gitignored). Download from ModelScope or HuggingFace.
3. **GPU requirement**: CUDA GPU required for training and reasonable inference speed. CPU inference supported but slow.
4. **Submodule**: `third_party/Matcha-TTS` is a git submodule -- clone with `--recursive` or run `git submodule update --init`.
5. **Matcha-TTS path**: Must append `third_party/Matcha-TTS` to `sys.path` before importing CosyVoice. See `example.py` for pattern.
6. **Config format**: HyperPyYAML (`.yaml` files) for model configs, Hydra for training configs.
7. **Model API**: Use `AutoModel(model_dir=...)` to auto-detect and instantiate the correct model class (CosyVoice, CosyVoice2, or CosyVoice3).
8. **Streaming**: Set `stream=True` in inference methods for chunked audio output. Uses kv-cache and SDPA for RTF optimization.
9. **ONNX/TRT**: JIT and TensorRT acceleration supported for Linux CUDA deployments via `load_jit=True` and `load_trt=True`.
10. **vLLM**: CosyVoice2 and CosyVoice3 support vLLM batch inference. Requires `load_vllm=True`.
11. **Portable Windows**: The `tts_more/` directory contains Windows portable packaging. PowerShell scripts `.ps1` and `.cmd` batch files for one-click launch.
12. **Training**: Uses DeepSpeed (Linux only) for distributed training. Configs in `conf/` directories.
13. **Commit style**: Apache 2.0 licensed. Keep fork changes isolated from upstream model logic.

## Tests

```bash
# Unit tests
python -m pytest tests/

# Portable release gate test
python tests/test_portable_release_gate.py

# Runtime safety test
python tests/test_tts_more_runtime_safety.py
```

## Avoid

- Modifying `third_party/Matcha-TTS` (tracked submodule)
- Hardcoding absolute paths -- use `ROOT_DIR = os.path.dirname(os.path.abspath(__file__))` pattern
- Importing CosyVoice without first appending `third_party/Matcha-TTS` to `sys.path`
- Using Python > 3.10 without testing (dependency constraints)
- Adding pip dependencies without updating `requirements.txt`
- Committing `pretrained_models/` or `.wav`/`.pt` files
