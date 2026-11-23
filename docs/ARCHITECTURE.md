# Architecture

Python orchestrates a DAG of cached, resumable **stages**. Deterministic local tools produce
evidence; the reasoning backend (agent CLI) only makes editorial decisions over compact,
evidence-referenced context; deterministic code turns those decisions into an EDL, framing
plans, renders and QA reports.

```mermaid
flowchart LR
  subgraph source["per source video (shared by all jobs)"]
    ingest --> vad & transcribe & scenes
    vad --> diarize & visual & audio
    ingest --> diarize & visual & audio
    scenes --> visual
    transcribe --> audio
    transcribe & diarize & vad & scenes & audio & visual --> structure["structure (L1)"]
    structure --> semantic["semantic (L2, LLM)"]
  end
  subgraph job["per job (editorial config)"]
    semantic --> candidates["candidates (prefilter)"]
    candidates --> discovery["discovery (LLM batches)"]
    discovery --> verify["verify (L4 packs, LLM)"]
    verify --> rank --> edl --> framing --> render["render + QA + repair"]
  end
```

Input is a local file or a URL. URLs are downloaded first by yt-dlp into
`workspace/downloads/` (reused per video id; best H.264/AAC streams up to 1080p merged into MP4);
the page's title, channel and description become source metadata that the semantic layer
passes to the reasoner. From ingest on, a downloaded video is an ordinary local source.

## Stages

| Stage | Scope | Output | Fingerprinted config |
|---|---|---|---|
| ingest | source | `audio.wav` (16 kHz mono), `audio.json` | `ingest` |
| vad | source | `vad.json` (Silero speech regions) | `vad` |
| transcribe | source | `transcript.json` (segments, words, probs; hallucination-flagged segments) | `asr` with `auto` resolved (model/device/compute) |
| diarize | source | `diarization.json` (turns, overlap, uncertainty notes) | `diarization` |
| scenes | source | `scenes.json`, `keyframes/*.jpg` | `scenes` |
| visual | source | `visual.json` (face samples, tracks, mouth activity, active speaker, shot types) | `vision` |
| audio | source | `audio_analysis.json` (RMS, onset, pitch, speech rate; laughter/applause/music/emphasis/silence events) | `audio` |
| structure | source | `structure.json` — Layer 1 | `structure` |
| semantic | source | `global.json` — Layer 2 | `semantic`, reasoner identity, prompt version, user metadata |
| candidates | job | `candidates.json` (30-50 windows) | `prefilter_count`, profile duration/topics |
| discovery | job | `discovery.json` (keep/priority/boundaries) | counts, batch size, reasoner, prompt version, profile |
| verify | job | `verification.json` (verdict, scores, refined bounds, titles, reasons) | context sizes, expansions, reasoner, prompt version, profile |
| rank | job | `selection.json` (selected / backup / rejected + codes, funnel) | `scoring`, final count, duration bounds |
| edl | job | `edl.json` (aspect-agnostic EDL) | padding, speaker names, `review.json` |
| framing | job | `framing.json` (per clip × aspect plans) | aspects, sizes, layouts, tracking, review layouts |
| render | job | MP4s + `.srt/.vtt/.ass`, `edl_final.json`, `qa/*.json`, exports | render/export/QA config |

Fingerprint = `sha256(stage, version, source sha256, config slice, dependency fingerprints)`.
Stages write to a temp dir and rename into `<owner>/stages/<stage>/<fp16>/` only after the
manifest is complete, so interrupted runs never leave partial cache entries.

### What re-runs when something changes (enforced by `tests/core/test_caching.py`)

| Change | Re-runs |
|---|---|
| Subtitle colors/fonts, title overlay, export quality | `render` only |
| Aspect ratio list | `framing`, `render` |
| Scoring weights / hard-rule thresholds | `rank` → `edl` → `framing` → `render` (no LLM calls) |
| Editorial profile (audience, tone, instructions, topics) | editorial stages only; never extraction or the global map |
| Human review edits (`review.json`) | `edl`, `framing`, `render` |
| Source video bytes | everything |

Inside stages, finer caches apply: LLM answers are cached by prompt hash in SQLite, and each
clip × aspect render is cached by a hash of exactly the inputs that affect its pixels/audio.

## Context engine

- **Layer 0 – raw evidence**: transcript (words with times/probabilities), VAD, diarization,
  scenes/keyframes, faces, audio curves/events, video metadata. Never rewritten.
- **Layer 1 – structure** (`StructuredContext`): sentences (word-index ranges, speaker +
  coverage confidence, question/terminal flags, scene and audio-event references), paragraphs,
  pauses, speaker runs and stats (with face-track mapping), lexical TextTiling topics.
  Diarization noise is contained here: short label flips glued into another speaker's
  unfinished phrase are relabelled (pause-separated one-word replies are kept); sentence
  boundaries come from punctuation, strong pauses, unpunctuated ASR segment ends and speaker
  changes, the latter only when the labels are rated reliable; run-on sentences over
  `max_sentence_s` split at their last clause comma/pause rather than mid-phrase. Diarization is
  rated reliable when 1-8 main speakers (≥ 3% talk time each) cover ≥ 90% of speech; the rating
  is stated in the semantic prompt. A sentence is *complete* (`terminal`) when it ends with
  . ? !, or, in a transcript whose ASR leaves sentence ends unpunctuated (fewer than half of its
  ≥ 0.6 s pauses follow . ? !), when a ≥ 0.6 s pause follows. On a fast Indonesian podcast
  (121 diarization labels, 15% of pauses punctuated) this turned 714 fragments into 387
  sentences and the 4 verified clips rejected as cut off into 0; English output is unchanged.
- **Layer 2 – semantics** (`GlobalContext`): one LLM pass over the compact transcript
  (`[id] text` lines with speaker/time headers per paragraph; chunked + merged for very long
  videos) → summary, topics, narrative units with `depends_on` / `pays_off` links,
  highlights, speaker roles. Profile-agnostic so it is shared by all jobs on the source.
- **Layer 3 – editorial** (`EditorialProfile`): audience, category, platforms, durations, tone,
  brand, topics to prioritize/avoid, free-form instructions, speaker display names.
- **Layer 4 – task context** (`ContextPack`): for one candidate — the candidate sentences,
  neighbours, its topic, overlapping and depended-on narrative units (summaries + first lines),
  shot/face/active-speaker notes, audio events, and locally detected dependency flags
  (starts with connector, leading reference, starts mid-sentence, answers a previous question,
  story continues, ends with a question, low ASR confidence…).

### Progressive retrieval (verify stage)
1. Start with `context_before/after` sentences; pre-expand when local flags indicate a
   dependency (setup before, payoff after).
2. Ask for a verdict. The model may answer `need_more_context` with how many sentences it needs
   before/after (bounded); the pack is expanded and the question re-asked (≤ `max_expansions`).
3. Still insufficient → rejected as `missing_context` (quality over quantity).
4. Deterministic boundary repair: a verified span that starts or ends inside an unfinished
   utterance (no terminal punctuation, < 1.2 s to the neighbour) is extended by up to two
   sentences per side; the change is recorded in the clip's editing notes.
Every decision records the sentence ids, units, keyframes, audio events and LLM cache keys used.

## Candidate funnel

| Step | Default size | Cost |
|---|---|---|
| Sentence-aligned windows within profile durations + seeds from L2 highlights/units | all | local |
| Heuristic prefilter (hook cues, completeness, coherence, Q&A, energy, events, density, faces, L2 hints, topic priority, dependency risk; NMS + topic diversity) | 40 | local |
| AI discovery (batches of 8, minimal context) | 18 | ~5 calls |
| Deep verification (L4 packs, progressive) | 8 | ~8-12 calls |
| Ranking (weights, hard rules, dedup) | 6 | local |

Hard rejections: missing context, incomplete explanation, cut-off start/ending (span still
inside an unfinished utterance after repair, regardless of diarization labels),
misrepresentation risk, avoid-topic, duration bounds, duplicates (more than 25% of the shorter
clip already inside a better selected clip — IoU missed long clips sharing a passage — or
TF-IDF similarity > 0.55), low score; QA adds "subtitles cannot be verified" and
visual-information checks after rendering.
Scores (0-10 per criterion) blend LLM judgement with local measurements (visual, standalone,
novelty) using configurable weights.

## Reasoning layer

`ReasoningEngine` wraps a backend (`claude-code`, `codex`, `command`, or none = heuristic):
strict JSON Schema generated from Pydantic models → backend structured output → Pydantic +
semantic validation (sentence ranges inside the shown context, ids complete…) → bounded repair
loop that feeds validator errors back → SQLite cache. Budgets per run, transient retry, quota
detection (`QuotaExceededError` stops the run; cached answers make the re-run resume), parallel
calls bounded by `max_parallel`, per-task model overrides (`task_models`). API-key environment
variables are stripped by default so subscription runs never silently switch to API billing.

## EDL, framing and rendering

- **EDL** (`edl.json`): source path/hash, padded start/end snapped between words, content
  start/end, sentence range, transcript, clip-relative word timings + speakers, title, hook,
  description, hashtags, editing notes, b-roll ideas, scores, reasons, evidence references;
  `edl_final.json` adds per-aspect `RenderSpec`s (framing plan, subtitle style, title overlay,
  music, export settings, output path, QA result).
- **Framing**: layout segments per clip × aspect (≥ 1.5 s each, contiguous) from dense face
  analysis inside the clip (fallback: the 2 fps visual samples, noted in the plan) — `crop`
  (follows the active speaker: diarization label → face mapping or mouth activity, `hold_s`
  hysteresis, hard cut on the new speaker's first word, dead-zone + smoothing + speed limit,
  face kept inside the window, hard cuts at scene changes and far subject jumps), `split` (two
  tracked panels when far-apart speakers alternate, or both listeners during sustained
  off-screen speech), `fit` (whole frame over a blurred background for slides, faceless or
  too-wide group shots), `full` (same-aspect scale). Human overrides per aspect.
  `subject_coverage` = share of on-screen speech whose speaker face is fully visible.
- **Render**: FFmpeg decode pipe → numpy/OpenCV compositor (threaded) → single FFmpeg encode
  with libass word-highlight subtitles (centred on the seam during split layouts), two-pass
  EBU R128 loudness normalization, optional ducked music; exact frame count and padded/trimmed
  audio for exact duration and A/V sync. Items are cached in `jobs/<job>/render_cache/<hash>`.
- **QA**: duration, word-boundary cuts, cut-off speech, subtitle sync/accuracy, ASR re-check of
  burned captions (with the transcription model by default: Whisper `base` misheard 31-84% of a
  fast Indonesian podcast whose captions `large-v3-turbo` matched within 3-17%), black frames,
  decode errors, loudness/true peak, silence, resolution, subject
  framing, screen content cropped, narrative completeness. Failures trigger targeted repairs
  (boundary shift, audio re-mux, head/tail trim, layout fallback, encoder fallback) on that clip
  only.

## Storage

```
workspace/
  clipper.db                     sources, jobs, stage_runs (time, cache hit, CPU/RAM/GPU), llm_calls, llm_cache, file_hashes
  downloads/                     videos fetched from URLs (yt-dlp), reused per video id
  sources/<source_id>/source.json
  sources/<source_id>/stages/<stage>/<fp>/manifest.json + artifacts
  jobs/<job_id>/job.json         config snapshot (source of truth for re-runs)
  jobs/<job_id>/review.json      human decisions/edits
  jobs/<job_id>/stages/...       editorial + render stages
  jobs/<job_id>/render_cache/<item_hash>/  per clip × aspect render + QA cache (hardlinked to exports)
  jobs/<job_id>/exports/<rank>_<clip>/  final MP4s, subtitles, metadata.json
  jobs/<job_id>/review.html, report.json
```

## Cost and bottlenecks

- Biggest compute: transcription (GPU float16 large-v3-turbo; CPU int8 `small` fallback),
  face analysis (sparse 2 fps globally, dense only inside selected clips), rendering
  (one encode per clip × aspect).
- Biggest reasoning cost: the global map (one pass over the transcript) and verification packs.
  Mitigations: compact transcript format, profile-agnostic global map shared across jobs,
  batched discovery, local prefilter, pre-expansion to avoid round trips, response cache,
  budgets. Codex's ~14k-token per-call overhead favors larger batches; Claude Code's custom
  system prompt keeps overhead ≈1.2k tokens.
- Metrics (`clipper report`): compute seconds per stage, stage and LLM cache hit rates, calls,
  prompt chars/estimated tokens, reported tokens, API-equivalent cost estimate, CPU/RAM/GPU
  averages, delivered clips and resources per delivered clip.

### Measured end-to-end run

21.4-min NASA interview (1280×720, 59.94 fps), RTX 2060 6 GB + Ryzen 9 4900H, Claude Code
(`sonnet`, Team plan) as reasoner, both aspects, default settings (`clipper report`):

| Stage | Wall time | Notes |
|---|---:|---|
| transcribe | 54 s | large-v3-turbo float16 on CUDA (≈24× realtime), 3,652 words |
| diarize | 178 s | CPU; 12 labels, 3 main speakers |
| scenes | 70 s | 3 scenes, 43 keyframes |
| visual | 153 s | 2 fps faces + mouth activity; 15 face tracks, the two astronauts as long stable ones |
| audio, vad, structure | 14 s | YAMNet events + emphasis |
| semantic + discovery + verify | 122 s | 14 Claude calls, 114k input / 25k output tokens |
| framing | 185 s | dense 8 fps face analysis inside the 6 clips |
| render + QA | 2,519 s | 12 renders at 0.43-0.56× realtime (libx264 `medium`, 60 fps), ASR re-check per render |

Funnel: 2,427 windows → 40 prefiltered → 13 kept by discovery → 8 verified → 6 selected plus
1 backup; 1 rejected as a duplicate. All 12 renders passed QA after two automatic boundary
repairs (one start trimmed to a clean gap, one end trimmed back to the previous clean sentence
end). Rendering dominates; `render.export.preset: veryfast` or
`render.export.video_codec: h264_nvenc` (NVIDIA driver ≥ 610 with this FFmpeg build) are the
levers. Re-runs after config edits only redo the affected stages (rank/edl re-ran in 0.1 s
after the dedup change; no LLM calls). A second job on the same video (`batch --review`) made
0 LLM calls: the global map is per source and the 13 discovery/verify answers came from the
response cache. Review edits on that job (end trim, layout override, rejection, manual clip)
re-ran only the EDL (0.1 s), then framing + rendering for the two approved clips.
