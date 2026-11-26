# Research: existing solutions, components, agent CLIs, constraints

Scope: what to reuse, what to build, and the constraints that shaped the design. Facts marked
**(measured)** were verified on the development machine (Windows 11, Ryzen 9 4900H, 15 GB RAM,
RTX 2060 6 GB) on 2026-11-11.

## 1. Existing open-source clippers

| Project | License | What it does | Take-away |
|---|---|---|---|
| [ClipsAI](https://github.com/ClipsAI/clipsai) | MIT | WhisperX transcript, TextTiling clip finding, pyannote diarization, face-based 9:16 resizing | Good reference for transcript-driven segmentation and resize; no editorial reasoning, no QA, pinned to an older torch stack |
| [FunClip](https://github.com/modelscope/FunClip) | see repo | FunASR transcription + LLM-assisted clipping, Gradio UI | Chinese-first ASR; LLM picks spans from raw transcript without a context engine |
| [openshorts](https://github.com/localhubs/openshorts), [autoclip](https://github.com/artbyjazi/autoclip), [video-clipping](https://github.com/angelarose210/video-clipping), [clippyme](https://github.com/fralapo/clippyme) | various | Whisper + LLM "viral moment" detection + face crop + captions | Same shape: isolated transcript chunks to an LLM, single 9:16 output, little verification |
| MediaPipe AutoFlip | Apache-2.0 | Saliency-driven reframing | C++ graph; not practical as a Python dependency on Windows. Its ideas (signal fusion, smooth camera path, cut-aware) inform our framing planner |

Conclusion: no existing tool has the parts that matter most here (whole-video context engine,
progressive retrieval, verified editorial decisions with traceable evidence, both aspect ratios
from one EDL, automated QA + targeted repair, multi-level caching). We reuse **components**,
not a whole tool.

## 2. Component choices

| Need | Options considered | Chosen | Why |
|---|---|---|---|
| ASR + word timestamps | faster-whisper (MIT), WhisperX (BSD-2), openai-whisper (MIT), whisper.cpp | **faster-whisper** (`word_timestamps=True`, DTW alignment) | Fastest on CPU and CUDA, int8/float16, Windows wheels, no torch. **(measured)** large-v3-turbo float16 on the RTX 2060: 21.4 min transcribed in 55.6 s (23× realtime); CPU `small` int8 ≈1× realtime. WhisperX is **not installable** here: every release either requires Python <3.14, pins `torch~=2.8` (no cp314 wheels) or pins `ctranslate2<4.5`/`av<16` — so `asr.alignment` only offers `whisper`. **(measured)** On a 48-min fast conversational Indonesian podcast (language detected `id`, p=1.00, 10.6× realtime) Whisper punctuated only 10% of its segment ends (English sample: 60%) and 15% of ≥0.6 s pauses (English: 86%): sentence ends there come from pauses |
| VAD / silence | Silero VAD (MIT), WebRTC VAD | **Silero VAD** (ONNX copy bundled with faster-whisper, run via onnxruntime) | Same model ASR uses; no torch. Streams in blocks (bounded memory) |
| Diarization | pyannote `community-1` (CC-BY-4.0, gated on Hugging Face, torch), sherpa-onnx + pyannote segmentation-3.0 (MIT) + speaker embeddings | **sherpa-onnx** + NeMo **TitaNet-small** embeddings (CC-BY-4.0), threshold 0.7; pyannote optional backend | No account/token, no torch. Embedding chosen empirically **(measured)**: on a 2-voice TTS dialogue TitaNet separated speakers at thresholds 0.3-0.7 (3D-Speaker models confused/over-split); on the sample, TitaNet@0.7 gave 12 labels / span purity 0.936 in 200 s vs. eres2net 43 labels in 1405 s. Labels are stored as unverified hints |
| Scene detection | PySceneDetect (BSD-3), FFmpeg `scdet` | **PySceneDetect** | Adaptive detector handles camera motion; frame-accurate cut list |
| Faces / subjects | OpenCV YuNet (model MIT), MediaPipe BlazeFace / FaceLandmarker (Apache-2.0) | **YuNet** detection + **MediaPipe FaceLandmarker** blendshapes for mouth activity | YuNet is robust on small faces; `jawOpen` gives an active-speaker signal without audio-visual models. MediaPipe ≥0.10.31 removed `mp.solutions`; only the Tasks API is used |
| Audio features / events | librosa (ISC); YAMNet via MediaPipe AudioClassifier (Apache-2.0); PANNs (torch) | **librosa** + **YAMNet** | Laughter/applause/music without torch; energy/pitch emphasis from librosa |
| Rendering | FFmpeg filters only; OpenCV compositor piped to FFmpeg | **FFmpeg + numpy/OpenCV compositor**, libass subtitles | Arbitrary crop paths, split screen and blurred fit with exactly one encode. `h264_nvenc` in FFmpeg 9 needs NVIDIA driver ≥ 610 (dev machine has 595 → libx264) |
| URL input | yt-dlp (Unlicense), pytubefix, browser extensions | **yt-dlp** Python package (`yt-dlp[default]`) | Most maintained YouTube/1000+ site downloader, pure Python (nothing for Smart App Control to refuse in its core). Since late 2025 YouTube needs an external JS runtime plus the `yt-dlp-ejs` scripts ([EJS guide](https://github.com/yt-dlp/yt-dlp/wiki/EJS)): Deno is enabled by default, Node ≥ 22 only on request, so `download.js_runtime: auto` passes the first runtime found on PATH. **(measured)** Node v24.22.1 solved the challenges; `-f "bv*+ba/b" -S res:1080,+codec:avc:m4a` picked H.264 1080p + AAC (merged to MP4 without re-encoding) |
| Storage | SQLite + JSON + Pydantic | as suggested | Inspectable, diff-able, no server |

Licensing note: the Gyan FFmpeg "essentials" build used on Windows is GPL (libx264). Using it
as an external executable is fine; redistributing it with a product has GPL obligations.

Compatibility note **(measured)**: faster-whisper 1.2.1's `decode_audio` fails with PyAV 19
(`av.open(..., metadata_errors=...)` raises `TypeError`); the pipeline always passes decoded
numpy audio, never file paths.

## 3. Agent CLIs for reasoning (subscription auth)

### Claude Code (officially supported, measured)
- Non-interactive: `claude -p --output-format json --json-schema '<schema>'` returns an envelope
  with `structured_output`, `usage`, `total_cost_usd`, `modelUsage`
  ([headless docs](https://code.claude.com/docs/en/headless)). **(measured)** Claude Code
  2.1.317 found inside the VS Code extension; `claude auth status` → `authMethod: claude.ai`,
  `subscriptionType: team`.
- We call it with `--tools ""` (pure reasoning), `--safe-mode` (no CLAUDE.md/hooks/plugins),
  `--strict-mcp-config`, `--no-session-persistence` and our own `--system-prompt`.
  **(measured)** overhead ≈1.25k input tokens per call; ~10 s wall per small Haiku call.
- `--bare` is recommended for scripts but **never reads OAuth credentials** (API key only), so it
  is not used.
- Terms ([legal & compliance](https://code.claude.com/docs/en/legal-and-compliance)): OAuth is
  for subscribers' ordinary use of the unmodified Claude Code binary; "advertised usage limits …
  assume ordinary, individual usage of Claude Code and the Agent SDK"; third parties may not
  offer Claude.ai login or route requests through users' subscription credentials. This project
  only launches the user's own, unmodified `claude` binary on the user's machine and never reads
  or stores credentials. Pro/Max have a 5-hour session limit plus weekly limits shared with the
  Claude apps ([plan article](https://support.claude.com/en/articles/11145838-using-claude-code-with-your-pro-or-max-plan));
  Team/Enterprise plans are under the Commercial Terms.
- If `ANTHROPIC_API_KEY` is set, Claude Code bills the API instead of the plan; the backend
  strips it unless `reasoning.claude_code.allow_api_key: true`.

### Codex CLI (officially supported, measured)
- `codex exec --json --output-schema schema.json -o last.json -` streams JSONL events
  (`turn.completed.usage`) and writes the final schema-conforming message
  ([non-interactive docs](https://developers.openai.com/codex/noninteractive)). Saved ChatGPT
  login is reused; ChatGPT-managed auth for automation is documented for trusted machines.
- **(measured)** Codex 0.167 with ChatGPT login: the user's configured default model
  (`gpt-6.1-sol`) is rejected ("not supported when using Codex with a ChatGPT account");
  `gpt-5.6-luna` works. `codex debug models` lists usable models (surfaced by `clipper doctor`).
  Overhead ≈14.2k input tokens per call (agent instructions) — Codex favors fewer, larger calls.
- Usage limits vary by plan with 5-hour and weekly windows shared with ChatGPT Work
  ([help article](https://help.openai.com/en/articles/11369540-using-codex-with-your-chatgpt-plan));
  ChatGPT Terms apply; for Plus/Pro, content may be used for training unless disabled in data
  controls — relevant if transcripts are confidential. `OPENAI_API_KEY`/`CODEX_API_KEY` are
  stripped unless `allow_api_key` is set.

### Consequences for the design
- Subscription usage is **not unlimited**: per-run budgets (`max_calls_per_run`,
  `max_prompt_chars_per_run`), a persistent response cache, and quota detection that stops the
  run cleanly; re-running resumes from cached answers.
- Reasoning is replaceable: `claude-code`, `codex`, a generic `command` backend (any CLI that
  prints JSON) and a deterministic `heuristic` mode for offline/CI use.
- Video never leaves the machine; only compact transcript excerpts and analysis notes are sent.

## 4. Windows constraints found during setup

- **Smart App Control (measured)** blocks unsigned executables/DLLs without reputation:
  uv-managed CPython venv launchers, console-script `.exe` trampolines, and the brand-new
  `ctranslate2 4.9.0` binaries were blocked; `ctranslate2 4.8.3` and the signed python.org
  interpreter are allowed. Hence: python.org Python 3.14, `ctranslate2==4.8.3` pinned, and
  commands run as `python -m clipper`, `python -m pytest`.
- **Its verdicts change over time (measured 2026-11-12).** A day after installation, modules
  that had loaded all along were refused: `sherpa-onnx 2.0.1`, `numba 0.68.1`, MediaPipe's
  `libmediapipe.dll` (1.2.0-1.2.3, loaded lazily through ctypes) and mypy's compiled core stayed
  refused even as fresh downloads (untrusted releases), while the same `pydantic-core 2.50.4`
  file was refused for a few minutes and then loaded again. Older releases loaded, so
  `sherpa-onnx==2.0.0`, `numba==0.68.0` and `mediapipe==1.1.1` are pinned, and mypy is built
  from source (`no-binary-package`, pure Python). Microsoft documents the mechanism: a
  confident cloud verdict first, otherwise a valid signature, and unsigned files are blocked.
  `python -m clipper` and `doctor` explain a refusal (file, package, remedy) instead of a
  traceback; MediaPipe refusals only degrade (no mouth activity, no YAMNet events) and say so.
- CUDA for CTranslate2 needs cuBLAS 12 + cuDNN 9 DLLs: provided by the `gpu` extra
  (`nvidia-cublas-cu12`, `nvidia-cudnn-cu12`) and registered at runtime with
  `os.add_dll_directory`.
- FFmpeg 9.0.1 essentials (winget `Gyan.FFmpeg.Essentials`) includes libass, loudnorm, ebur128,
  blackdetect, silencedetect, sidechaincompress, libx264 and h264_nvenc.
