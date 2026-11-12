"""Benchmark runner.

Dataset YAML::

    name: podcasts-v1
    target: render            # or "edl" to skip rendering
    match_iou: 0.5
    overrides: {reasoning: {backend: claude-code}}
    videos:
      - path: data/samples/startalk_iss.mp4
        profile: profiles/science.yaml          # optional
        job: <existing job id>                  # optional: evaluate without re-running
        reference_transcript: data/samples/startalk_iss.srt
        reference_clips:                        # human-reviewed good clips (source seconds)
          - {start: 312.0, end: 361.5, label: "loud station"}

Primary metric: quality of delivered clips (precision vs references, completeness,
duplicates, QA), not clip count. Usage/resources per delivered clip are reported alongside.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field
from rich.console import Console
from rich.table import Table

from clipper.app import Session, cached_output, new_session, open_session, run_until
from clipper.config import deep_merge, load_config
from clipper.context.text import TfIdf, content_tokens, cosine, starts_with_connector
from clipper.editorial.common import ends_inside_utterance, starts_inside_utterance
from clipper.errors import ClipperError
from clipper.evaluation.metrics import corpus_wer, match_clips, read_reference_text
from clipper.render.subtitles import normalize_words
from clipper.reporting.report import build_report
from clipper.schemas.common import Model, shared_ratio
from clipper.schemas.context import StructuredContext
from clipper.schemas.edl import EDL, FramingSet
from clipper.schemas.qa import QAReport
from clipper.schemas.transcript import Transcript
from clipper.storage.io import read_model

# Fixed evaluation definitions (independent of the pipeline's scoring config).
EVAL_DUP_SHARED = 0.25
EVAL_DUP_SIMILARITY = 0.6


class RefClip(Model):
    start: float
    end: float
    label: str | None = None


class BenchVideo(Model):
    path: str = Field(description="Video file or URL")
    profile: str | None = None
    job: str | None = None
    reference_transcript: str | None = None
    reference_clips: list[RefClip] = Field(default_factory=list)
    metadata: dict[str, str] = Field(default_factory=dict)


class BenchDataset(Model):
    name: str
    target: Literal["edl", "render"] = "render"
    match_iou: float = 0.5
    overrides: dict[str, Any] = Field(default_factory=dict)
    videos: list[BenchVideo]


class VideoResult(Model):
    path: str
    job_id: str
    selected: int
    references: int
    matched: int
    precision: float | None
    recall: float | None
    boundary_mae_start: float | None
    boundary_mae_end: float | None
    duplicate_rate: float
    completeness_rate: float | None
    human_approval_rate: float | None
    transcript_wer: float | None
    subtitle_qa_pass_rate: float | None
    framing_coverage_mean: float | None
    qa_pass_rate: float | None
    compute_seconds: float
    llm_calls: int
    llm_input_tokens: int
    llm_output_tokens: int
    delivered_clips: int
    per_delivered_clip: dict[str, float]


class BenchResults(Model):
    dataset: str
    videos: list[VideoResult]
    aggregate: dict[str, float | None]


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def evaluate_session(session: Session, video: BenchVideo, dataset: BenchDataset) -> VideoResult:
    assert session.job is not None
    edl_out = cached_output(session, "edl")
    if edl_out is None:
        raise ClipperError(f"job {session.job.job_id} has no EDL for its current configuration")
    edl = edl_out.load("edl.json", EDL)
    # The AI's selection, whatever the reviewer decided: human-rejected picks still count as
    # predictions (and as rejections in the approval rate); human-added clips do not.
    clips = [c for c in edl.clips if c.decision_source != "human"]
    spans = [(c.start, c.end) for c in clips]
    refs = [(r.start, r.end) for r in video.reference_clips]
    matches = match_clips(spans, refs, dataset.match_iou) if refs else []

    structure = session.pipeline.ensure("structure").load("structure.json", StructuredContext)
    sents = structure.sentences
    complete = [
        sents[c.sentence_end - 1].terminal
        and not starts_with_connector(sents[c.sentence_start].text)
        and not starts_inside_utterance(sents, c.sentence_start)
        and not ends_inside_utterance(sents, c.sentence_end)
        for c in clips
    ]
    docs = [content_tokens(c.transcript) for c in clips]
    model = TfIdf(docs)
    vecs = [model.vector(d) for d in docs]
    dup: set[int] = set()
    for i in range(len(clips)):
        for j in range(i + 1, len(clips)):
            shared = shared_ratio(*spans[i], *spans[j])
            if shared > EVAL_DUP_SHARED or cosine(vecs[i], vecs[j]) > EVAL_DUP_SIMILARITY:
                dup.update((i, j))

    review = session.ws.load_review(session.job.job_id)
    decisions = [review.clips[c.clip_id].decision for c in clips if c.clip_id in review.clips]
    decided = [d for d in decisions if d is not None]

    transcript_wer = None
    if video.reference_transcript:
        transcript = session.pipeline.ensure("transcribe").load("transcript.json", Transcript)
        ref_words = normalize_words(read_reference_text(Path(video.reference_transcript)))
        hyp_words = normalize_words(" ".join(w.text for w in transcript.words))
        transcript_wer = round(corpus_wer(ref_words, hyp_words), 4)

    qa_reports: list[QAReport] = []
    coverage: list[float] = []
    render = cached_output(session, "render") if dataset.target == "render" else None
    if render is not None:
        qa_reports = [read_model(p, QAReport) for p in sorted(render.dir.glob("qa/*.json"))]
    framing = cached_output(session, "framing") if dataset.target == "render" else None
    if framing is not None:
        coverage = [p.subject_coverage for p in framing.load("framing.json", FramingSet).plans]
    sub_checks = [
        c.passed
        for r in qa_reports
        for c in r.checks
        if c.name in {"subtitle_sync", "subtitle_accuracy", "subtitles_unverifiable"}
    ]
    rep = build_report(session)
    return VideoResult(
        path=video.path,
        job_id=session.job.job_id,
        selected=len(clips),
        references=len(refs),
        matched=len(matches),
        precision=round(len(matches) / len(clips), 4) if clips and refs else None,
        recall=round(len(matches) / len(refs), 4) if refs else None,
        boundary_mae_start=_mean([abs(spans[i][0] - refs[j][0]) for i, j, _ in matches]),
        boundary_mae_end=_mean([abs(spans[i][1] - refs[j][1]) for i, j, _ in matches]),
        duplicate_rate=round(len(dup) / len(clips), 4) if clips else 0.0,
        completeness_rate=_mean([float(x) for x in complete]),
        human_approval_rate=(
            round(sum(1 for d in decided if d == "approve") / len(decided), 4) if decided else None
        ),
        transcript_wer=transcript_wer,
        subtitle_qa_pass_rate=_mean([float(x) for x in sub_checks]),
        framing_coverage_mean=_mean(coverage),
        qa_pass_rate=_mean([float(r.passed) for r in qa_reports]),
        compute_seconds=rep.compute_seconds,
        llm_calls=rep.llm_calls,
        llm_input_tokens=rep.llm_input_tokens,
        llm_output_tokens=rep.llm_output_tokens,
        delivered_clips=rep.delivered_clips,
        per_delivered_clip=rep.per_delivered_clip,
    )


def run_benchmark(
    dataset_path: Path, config_path: Path | None, base_overrides: dict[str, Any]
) -> BenchResults:
    try:
        data = yaml.safe_load(dataset_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ClipperError(f"cannot read dataset {dataset_path}: {exc}") from exc
    dataset = BenchDataset.model_validate(data)
    overrides = deep_merge(base_overrides, dataset.overrides)
    results: list[VideoResult] = []
    for video in dataset.videos:
        profile = Path(video.profile) if video.profile else None
        cfg = load_config(config_path, profile, overrides)
        if video.job:
            session = open_session(cfg, video.job)
        else:
            session = new_session(video.path, cfg, user_metadata=dict(video.metadata))
        try:
            run_until(session, dataset.target)
            results.append(evaluate_session(session, video, dataset))
        finally:
            session.close()
    keys = [
        "precision",
        "recall",
        "boundary_mae_start",
        "boundary_mae_end",
        "duplicate_rate",
        "completeness_rate",
        "human_approval_rate",
        "transcript_wer",
        "subtitle_qa_pass_rate",
        "framing_coverage_mean",
        "qa_pass_rate",
        "compute_seconds",
        "llm_calls",
    ]
    aggregate: dict[str, float | None] = {}
    for key in keys:
        vals = [float(getattr(r, key)) for r in results if getattr(r, key) is not None]
        aggregate[key] = _mean(vals)
    return BenchResults(dataset=dataset.name, videos=results, aggregate=aggregate)


def print_results(console: Console, results: BenchResults) -> None:
    table = Table(
        "video",
        "job",
        "sel",
        "P",
        "R",
        "dStart",
        "dEnd",
        "dup",
        "complete",
        "WER",
        "QA",
        "LLM calls",
        "compute s",
    )

    def f(x: float | None, pct: bool = False) -> str:
        if x is None:
            return "-"
        return f"{x:.0%}" if pct else f"{x:.2f}"

    for r in results.videos:
        table.add_row(
            Path(r.path).name,
            r.job_id,
            str(r.selected),
            f(r.precision, True),
            f(r.recall, True),
            f(r.boundary_mae_start),
            f(r.boundary_mae_end),
            f(r.duplicate_rate, True),
            f(r.completeness_rate, True),
            f(r.transcript_wer),
            f(r.qa_pass_rate, True),
            str(r.llm_calls),
            f"{r.compute_seconds:.0f}",
        )
    console.print(table)
    console.print("aggregate: " + ", ".join(f"{k}={v}" for k, v in results.aggregate.items()))
