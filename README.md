# ai-video-clipper

**Local-first, context-aware AI video clipper.** Long-form video goes in (podcasts, interviews,
webinars, lectures; a local file or a YouTube link). Reviewed, subtitle-burned **9:16 and 16:9**
clips come out, each with the evidence and reasoning behind it.

![Python](https://img.shields.io/badge/python-3.12--3.14-3776AB)
![Platform](https://img.shields.io/badge/platform-Windows%2011%20x64-0078D6)
![mypy](https://img.shields.io/badge/mypy-strict-2A6DB2)
![ruff](https://img.shields.io/badge/lint-ruff-D7FF64)

Media analysis runs entirely on your machine. The editorial calls (which moments stand on
their own, where they start and end, what to title them) come from an agent CLI you are already
logged into (**Claude Code** or **Codex CLI**), any other CLI, or no LLM at all. Deterministic
code turns those calls into an edit decision list (EDL), framing plans, renders and QA reports.

## Highlights

- **Video never leaves your machine.** FFmpeg, faster-whisper (word timestamps), Silero VAD,
  sherpa-onnx diarization, PySceneDetect, YuNet + MediaPipe faces and librosa/YAMNet audio
  events all run locally. Only compact transcript excerpts and analysis notes reach the reasoner.
- **Bring your own reasoner.** Claude Code or Codex CLI on your existing subscription, any CLI
  through the `command` backend, or the deterministic `heuristic` editor with zero usage.
- **A context engine, not transcript chunks.** Raw evidence → structure → whole-video semantic
  map → editorial profile → per-decision context packs that expand only when the model asks.
- **Traceable decisions.** Every clip records the sentences, narrative units, keyframes, audio
  events and LLM cache keys it was decided on.
- **One EDL, any aspect ratio.** Active-speaker crop, two-speaker split screen or blurred fit;
  word-highlight subtitles; two-pass EBU R128 loudness normalization.
- **QA with targeted repair.** Cut-off speech, caption accuracy (ASR re-check of the burned
  subtitles), A/V sync, loudness, black frames and framing are checked per render; a failure
  repairs only that clip.
- **Content-addressed caching.** Stages are keyed by source hash + config slice: new subtitle
  colors only re-render, new weights only re-rank, and nothing re-transcribes unless the source
  changes.
- **Human in the loop.** Inspect, trim, retitle, approve, reject or add clips before anything
  is rendered.

## How it works

```mermaid
flowchart LR
  src["Video file or URL"] --> ev["Evidence (local)<br/>ASR · VAD · diarization<br/>scenes · faces · audio events"]
  ev --> ctx["Context engine<br/>L1 structure · L2 semantic map"]
  ctx --> fun["Editorial funnel<br/>prefilter → discovery → verify → rank"]
  fun --> edl["EDL"]
  edl --> frm["Framing<br/>crop · split · fit"]
  frm --> out["Render + QA + repair<br/>9:16 / 16:9 clips"]
  llm[("Reasoner<br/>Claude Code · Codex<br/>command · heuristic")] -.-> ctx
  llm -.-> fun
```

The pipeline is a DAG of cached, resumable stages. Per-source stages (transcription,
diarization, scenes, faces, audio, structure, semantic map) are shared by every job on that
video; per-job stages hold the editorial choices. Candidates narrow through a funnel so the
expensive reasoning only sees the best few:

| Funnel step | Default size | Cost |
|---|---:|---|
| Sentence-aligned windows within the profile's durations, plus seeds from the semantic map | all | local |
| Heuristic prefilter (hook cues, completeness, Q&A, energy, audio events, faces, topic priority, dependency risk; NMS + topic diversity) | 40 | local |
| AI discovery (batches of 8, minimal context) | 18 | ~5 calls |
| Deep verification (context packs with progressive expansion) | 8 | ~8-12 calls |
| Ranking (weights, hard rules, de-duplication) | 6 | local |

During verification the model may answer `need_more_context`: the pack grows (bounded) and the
question is asked again. A clip that still lacks context is rejected as `missing_context`
(quality over quantity). Full design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Measured run

A 21.4-minute NASA interview (1280×720, 59.94 fps) on an RTX 2060 6 GB + Ryzen 9 4900H, Claude
Code (`sonnet`) as reasoner, both aspects, default settings:

| Stage | Wall time | Notes |
|---|---:|---|
| transcribe | 54 s | large-v3-turbo float16 on CUDA (≈24× realtime), 3,652 words |
| diarize | 178 s | CPU; 12 labels, 3 main speakers |
| scenes | 70 s | 3 scenes, 43 keyframes |
| visual | 153 s | 2 fps faces + mouth activity; 15 face tracks |
| audio, vad, structure | 14 s | YAMNet events + emphasis |
| semantic + discovery + verify | 122 s | 14 Claude calls, 114k input / 25k output tokens |
| framing | 185 s | dense 8 fps face analysis inside the 6 clips |
| render + QA | 2,519 s | 12 renders at 0.43-0.56× realtime (libx264 `medium`, 60 fps), ASR re-check per render |

- **Funnel:** 2,427 windows → 40 prefiltered → 13 kept → 8 verified → 6 selected + 1 backup.
- **QA:** all 12 renders passed after two automatic boundary repairs.
- **Usage:** ≈ $0.53 at API prices, covered by the subscription. A second job on the same video
  made **0** LLM calls (shared semantic map + response cache).
- **Re-runs:** after a de-duplication rule change, `rank` and `edl` re-ran in 0.1 s with no LLM
  calls.
- Rendering dominates. `render.export.preset: veryfast` or
  `render.export.video_codec: h264_nvenc` are the levers.

## Tech stack

| Area | Components |
|---|---|
| Core | Python 3.12-3.14, uv, Typer + Rich CLI, Pydantic v2 contracts, SQLite + JSON artifacts |
| Speech | faster-whisper / CTranslate2 (large-v3-turbo float16 on CUDA, `small` int8 on CPU), Silero VAD |
| Speakers | sherpa-onnx with pyannote segmentation-3.0 + NeMo TitaNet-small embeddings |
| Vision | PySceneDetect, OpenCV YuNet, MediaPipe FaceLandmarker (mouth activity → active speaker) |
| Audio | librosa (energy, pitch, speech rate), YAMNet (laughter, applause, music) |
| Reasoning | Claude Code (`claude -p --json-schema`), Codex CLI (`codex exec --output-schema`), generic `command`, `heuristic` |
| Rendering | FFmpeg + numpy/OpenCV compositor, libass word-highlight subtitles, EBU R128 loudness |
| Ingest | yt-dlp (YouTube needs Node.js ≥ 22 or Deno ≥ 2.3) |
| Quality | pytest (unit + media tests), ruff, mypy `--strict` |

Why each component was chosen, with measurements: [docs/RESEARCH.md](docs/RESEARCH.md).

## Setup lokal untuk teman / channel bersama

Lihat **[panduan setup macOS, Windows, Linux, AI sendiri, dan channel @dapetmomen bersama](docs/SETUP_LOCAL_ID.md)**.
Clone tidak membawa token YouTube, login AI, atau video. Gunakan satu laptop uploader aktif
untuk channel bersama. Batas upload aplikasi: 10 per 24 jam; jadwal tayang tetap 3 per hari.

## Install

Windows 11 x64 is the primary, tested platform; dependency versions are pinned to releases that
ship `win_amd64` wheels.

1. **FFmpeg:** `winget install Gyan.FFmpeg.Essentials`. Open a new shell afterwards (the tool
   also finds the winget install on its own).
2. **Python 3.12-3.14 from python.org**, plus [uv](https://docs.astral.sh/uv/). Create the venv
   from the python.org interpreter, because Smart App Control blocks uv-managed Python launchers:

   ```powershell
   uv venv --python "$env:LOCALAPPDATA\Programs\Python\Python314\python.exe" .venv
   uv sync --extra gpu      # --extra gpu adds CUDA 12 cuBLAS/cuDNN for NVIDIA GPUs
   ```

   `uv sync` follows `.python-version` (3.14). If you build the venv from another python.org
   version, change that file too; otherwise uv replaces the venv with a uv-managed Python.
3. **A reasoning CLI** (optional, recommended), logged in with your own account:
   - Claude Code: `claude login` (Pro/Max/Team). `claude -p` must work in a terminal.
   - Codex CLI: `codex login` (ChatGPT plan). Pick a model listed by `codex debug models` and set
     `reasoning.codex.model`; the CLI's default model may not be available with a ChatGPT login.
4. **For YouTube links:** a JavaScript runtime on PATH, Node.js ≥ 22
   (`winget install OpenJS.NodeJS.LTS`) or Deno ≥ 2.3 (`winget install DenoLand.Deno`). yt-dlp
   itself comes with `uv sync`.
5. **Check everything:** `.venv\Scripts\python.exe -m clipper doctor` (`--probe` makes one tiny
   real call per logged-in CLI).

Always run `python -m clipper …`; console-script `.exe` shims are blocked by Smart App Control.
Models (Whisper, YuNet, MediaPipe, YAMNet, sherpa-onnx) download on first use into
`%LOCALAPPDATA%\clipper\models` (override with `paths.models_dir` or `CLIPPER_CACHE_DIR`).

## Local browser studio

Run the browser UI from the project directory with the project's Python environment:

```bash
# macOS / Linux
.venv/bin/python -m clipper serve

# Windows
.venv\Scripts\python.exe -m clipper serve
```

Open **http://127.0.0.1:8765**. Paste a single YouTube video link, choose AI moments,
most replayed, or both, and select vertical, horizontal, or both output formats. The optional
five-minute test processes only the beginning of the video. Processing is queued locally;
refreshing or closing the browser does not stop the server's worker. Keep the server running.
Interrupted work can be resumed from the UI using cached pipeline stages.
If an agent sandbox prevents the reasoning CLI from opening its runtime database or local
app-server connection, start the studio from a normal terminal or grant that server process
the required runtime permissions. Resuming then reuses the completed analysis.

The studio returns all distinct moments that pass the editorial quality rules, rather than a
fixed six-clip target. Replay intensity is used only when YouTube provides it; otherwise the UI
explains the fallback to AI analysis. A replay signal never overrides context or fidelity rules.
Existing CLI jobs are visible, and manually selected clips are explicitly labeled.

Preview a clip, rate it from one to five stars, optionally add a comment, and download its MP4.
Use **Unduh semua klip** for one ZIP named after the source video's YouTube title; it contains
the currently selected aspect. Bulk feedback defaults to unrated clips; explicitly choosing all clips replaces existing
feedback after confirmation. Individual ratings stay editable. Each clip also has an editable caption ready to copy, including the
original video link.
Ratings remain editable and persist in `workspace/studio.sqlite3`. Balanced examples of past
positive and negative feedback are included in **subsequent jobs' editorial prompts**. This is
preference guidance, not weight fine-tuning, and does not retrospectively rerank existing jobs.
Video media, models, and rendered exports remain in the existing local workspace.

The server binds only to loopback, rejects cross-origin writes, and serves clip files only from
the corresponding job's exports. Its API contract is available at `/openapi.json`.
Use `--port 8766` if the default port is already occupied.

## Quick start

```powershell
$py = ".venv\Scripts\python.exe"

# Full pipeline: analysis -> AI editorial decisions -> 9:16 + 16:9 renders -> QA
& $py -m clipper run talk.mp4 --aspect both --backend claude-code --title "Episode 12"

# A YouTube link works wherever a file does (quotes keep the & in the URL)
& $py -m clipper run "https://www.youtube.com/watch?v=VIDEO_ID" --review

# Channel profile + instructions
& $py -m clipper run talk.mp4 -p examples\profiles\science-podcast.yaml `
    --instructions "focus on career advice" --clips 5 --min 25 --max 75
```

## Review workflow

```powershell
& $py -m clipper run talk.mp4 --review            # stop after the EDL
& $py -m clipper clips latest                     # ranked clips, scores, reasons
& $py -m clipper show latest c007                 # decision trail + evidence
& $py -m clipper edit latest c007 --end 812.4 --title "Why the station is never quiet"
& $py -m clipper edit latest c003 --layout 9:16=fit
& $py -m clipper approve latest c007 c003
& $py -m clipper reject latest c012
& $py -m clipper add-clip latest --start 1201.5 --end 1259
& $py -m clipper render latest --require-approval
& $py -m clipper report latest                    # usage/cost/cache/hardware + review.html
```

- Review edits re-run only the EDL and rendering, never the LLM. They take effect on the next
  `resume <job> --until edl` or `render`; until then `clips` lists the recorded decisions and
  says the EDL is stale.
- Manual clips (`add-clip`, snapped to whole words) are approved unless rejected.
- To undo a decision, delete the clip's entry from `jobs/<job>/review.json`.

## Commands

| Command | Purpose |
|---|---|
| `run VIDEO\|URL` | New job; runs to `render` (or `--review` → stops after `edl`, `--until STAGE`) |
| `resume JOB` | Continue/re-run a job with its saved config plus overrides; prints which stages will run |
| `render JOB` | Render after review; `--aspect`, `--require-approval`, `--set` style overrides |
| `analyze VIDEO\|URL` | Evidence + context only (transcript, scenes, faces, audio, topics, global map) |
| `clips`, `show`, `status`, `jobs` | Inspect ranked clips, one clip's decision trail, cache state, jobs |
| `approve`, `reject`, `edit`, `add-clip` | Human review (writes `jobs/<job>/review.json`) |
| `report JOB` | Stage compute times, cache hit rates, LLM calls/tokens/context size, CPU/RAM/GPU, clips per QA status; writes `review.html` + `report.json` |
| `batch INPUT…` | Many videos (files, globs or URLs) sequentially; stops cleanly on a usage limit |
| `eval DATASET.yaml` | Benchmark against human-reviewed reference clips (format in `src/clipper/evaluation/benchmark.py`) |
| `doctor [--probe]` | FFmpeg filters/encoders, CUDA, native modules, yt-dlp + JS runtime, model dir, agent CLIs + login state + Codex models |

Job references accept a full id, a unique prefix, or `latest`.

## Configuration

Precedence: defaults < `clipper.yaml` (cwd or `--config`) < `--profile` YAML < CLI flags <
`--set key.path=value` (repeatable, YAML-typed; available on `run`, `resume`, `render`,
`batch`). Start from [examples/clipper.yaml](examples/clipper.yaml) and
[examples/profiles/science-podcast.yaml](examples/profiles/science-podcast.yaml).

Each job stores its full config snapshot in `jobs/<job>/job.json`. `resume` and `render` start
from that snapshot and re-run only the stages whose inputs changed (enforced by
`tests/core/test_caching.py`):

| Change | Re-runs |
|---|---|
| Subtitle colors/fonts, title overlay, export quality | `render` only |
| Aspect ratio list | `framing`, `render` |
| Scoring weights / hard-rule thresholds | `rank` → `edl` → `framing` → `render` (no LLM calls) |
| Editorial profile (audience, tone, instructions, topics) | editorial stages only; never extraction or the global map |
| Human review edits (`review.json`) | `edl`, `framing`, `render` |
| Source video bytes | everything |

**Aspect ratios.** `--aspect` accepts `vertical`, `horizontal`, `both`, `square` or a list such as
`9:16,1:1`. Re-rendering a finished job in another aspect runs only framing + rendering:
`python -m clipper render <job> --aspect 1:1`.

**Subtitle styles.** `render.subtitles.template` and `render.subtitles_landscape.template`:
`bold-pop` (default, yellow active word), `clean` (no highlight, soft shadow), `boxed` (opaque
box), `neon` (uppercase, green active word). A template only sets the look; explicitly configured
fields (font, colors, outline…) override it, and sizes/margins stay per aspect. Titles wrap
inside the safe area and shrink (down to 60%) or ellipsize instead of overflowing. Restyling
only re-renders:

```powershell
python -m clipper render <job> --set render.subtitles.template=boxed --set render.subtitles.highlight_color=#4FC3F7
```

**YouTube and other links.** `run`, `analyze`, `batch` and `eval` accept a URL wherever they take
a video file. yt-dlp downloads it once into `workspace/downloads/` with `-f "bv*+ba/b"`,
preferring the best H.264/AAC streams up to 1080p (merged into MP4 without re-encoding), and
later runs of the same URL reuse the file. The page's title, channel and description become
video metadata for the reasoner; `--title`/`--meta` override them. Playlist links are refused,
and a `&t=…` start time is ignored (the whole video is processed). Settings: `download.format`,
`download.max_resolution` (e.g. `--set download.max_resolution=2160` for sharper 9:16 crops, at
the cost of time) and `download.js_runtime`.

**Languages.** The spoken language is detected automatically (`asr.language` forces one) and
titles, hooks and descriptions are written in it (`profile.output_language` overrides).
Tested on English and Indonesian. When the ASR leaves sentence ends unpunctuated, as Whisper
does with fast conversational Indonesian, sentences end at clear pauses instead, and noisy
speaker labels no longer split sentences.

## Reasoning backends and usage limits

| Backend | Auth | Notes |
|---|---|---|
| `claude-code` | your `claude login` (subscription) | `claude -p --json-schema`, no tools, safe mode; ~1.2k tokens overhead/call |
| `codex` | your `codex login` (ChatGPT plan) | `codex exec --output-schema`, read-only sandbox; ~14k tokens overhead/call, so larger batches pay off |
| `command` | whatever the CLI uses | `reasoning.command.argv` template; stdout must contain the JSON answer |
| `heuristic` | none | deterministic local editor; lower quality, zero usage |

Every answer goes through the same path: strict JSON Schema generated from Pydantic models →
structured output → Pydantic + semantic validation → a bounded repair loop that feeds validator
errors back → SQLite response cache.

Subscriptions have 5-hour/weekly limits shared with the vendors' apps, so the tool does not
assume unlimited use:

- `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` and `CODEX_API_KEY` are stripped from the CLI
  environment unless `allow_api_key: true`, so runs never switch to pay-as-you-go silently.
- `max_calls_per_run` and `max_prompt_chars_per_run` cap each run; every validated answer is
  cached.
- A usage-limit error stops the run with a message; `resume` continues from the cache later.

Typical usage per 20-60 min video with defaults: 1 global-map call (+1 merge for very long
videos), ~5 discovery calls, 8-12 verification calls.

## Outputs

`workspace/jobs/<job>/exports/<rank>_<clip>/` contains:

- `9x16.mp4`, `16x9.mp4`
- `.srt`, `.vtt` and `.ass` subtitles
- `metadata.json`: source timestamps, title, hook, description, hashtags, scores, reasons,
  evidence references, render spec, QA results

`edl_final.json` in the render stage directory is the complete edit decision list.
`review.html` shows players, keyframes, scores and the exact review commands.

## Troubleshooting

<details>
<summary><b>Windows Smart App Control refuses a module</b></summary>

Smart App Control asks Microsoft's cloud service whether each unsigned native module (most
Python wheels) is safe and blocks it when the service cannot decide. Those verdicts change over
time: on the development machine, modules that had loaded for a day were refused the next day.
Releases it kept refusing are pinned to older ones it accepts (see the comments in
`pyproject.toml`), and mypy is built from source so it contains no native code.

When a module is refused, `python -m clipper` names the file, its package and the fix instead of
printing a traceback, and `python -m clipper doctor` checks every native module the pipeline
loads.

1. Retry after a few minutes: some refusals lift by themselves.
2. Still refused: Windows does not trust that release. Constrain the package to an older release
   in `pyproject.toml` (for example `"sherpa-onnx<2.0.1"`), then run `uv lock` and
   `uv sync --extra gpu`.

Turning Smart App Control off removes the problem at the cost of that protection. Windows 11
updates since 2026 allow switching it back on without reinstalling Windows (Windows Security →
App & browser control → Smart App Control settings).

</details>

<details>
<summary><b>YouTube downloads start failing</b></summary>

YouTube changes often. Update yt-dlp with `uv lock --upgrade-package yt-dlp`, then
`uv sync --extra gpu`, and make sure Node.js ≥ 22 or Deno ≥ 2.3 is on PATH
(`python -m clipper doctor` checks both).

</details>

## Development

```powershell
& $py -m pytest            # unit + media tests (model tests download small Whisper models)
& $py -m ruff check src tests
& $py -m mypy
```

```text
src/clipper/
├── media/ asr/ vision/ audio/   evidence stages
├── context/                     context layers 1, 2 and 4
├── editorial/                   candidate funnel + EDL
├── reasoning/                   backends + engine (schema, validation, repair, cache)
├── render/                      framing, compositor, subtitles, encode
├── qa/                          checks + targeted repairs
├── pipeline/                    stage framework + registry
├── schemas/                     Pydantic contracts
├── reporting/ evaluation/       reports and benchmark metrics
└── storage/                     workspace + SQLite
```

## Responsible use

- Only download and process videos you own or have permission to use; YouTube's Terms of
  Service restrict downloading.
- Run the reasoning CLIs on your own machine with your own account. The tool launches your
  unmodified CLI and never reads or stores credentials; provider terms are summarized in
  [docs/RESEARCH.md](docs/RESEARCH.md#3-agent-clis-for-reasoning-subscription-auth).
- The Windows FFmpeg "essentials" build is GPL (libx264): using it as an external executable is
  fine, redistributing it carries GPL obligations.


### YouTube autopilot (local)

The studio's YouTube panel connects a Desktop OAuth client stored at
`workspace/youtube/client.json`. Tokens are stored with owner-only permissions in the ignored
workspace. OAuth checks that the selected channel matches `@dapetmomen`. Enable autopilot explicitly
on one designated upload laptop after login. Login requires upload and read-only YouTube permissions. Google OAuth Testing projects
may require consent again after seven days; production configuration is needed for long use.

After connection, the local worker checks the uploads playlists of Rockaroma ID (Kasih Paham
Bro), Gofar Hilman (Grind Boys episodes), Authenticity ID (Naik Clas), and ABG Siniar every six
hours. It considers the latest 30 uploads per channel, skips already processed videos and live
streams, and accepts episodes between 20 minutes and four hours. One new episode is queued at
a time while there are fewer than nine future upload slots. Only clips from automatically
selected episodes with passed vertical-render QA enter the upload queue. Historical manual
jobs are not published automatically.

Slots are 12:00, 16:00, and 19:00 Asia/Jakarta, with at least two hours of upload lead time.
These are initial test times, not channel-specific audience analytics. Uploads use resumable
sessions and private visibility with `publishAt`; YouTube handles publication after scheduling.
Ambiguous upload failures are held for inspection in YouTube Studio to prevent duplicates.
Stopping autopilot prevents new work; videos already scheduled on YouTube remain scheduled.
Keep the Mac and server awake for discovery, clipping, and uploading. Vercel Hobby and Workers
Free cannot host the existing long-running Whisper/FFmpeg pipeline. Nothing is publicly deployed.

Upload sessions are limited to 10 per rolling 24 hours in the local workspace. Known YouTube
upload-limit rejections defer the whole uploader for 24 hours while keeping clips queued.
Machine-specific config belongs in ignored `clipper.local.yaml`; see the setup guide above.
