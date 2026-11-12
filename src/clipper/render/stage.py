"""Render stage: every approved clip x aspect -> MP4 (+ ASS/SRT/VTT), QA, targeted repair,
item cache and publication to ``<job>/exports``.

Item cache: ``<job_dir>/render_cache/<item_hash>/`` where the hash covers the source,
the clip fields that change pixels/audio, the full ``RenderSpec`` (incl. framing plan) and
``RENDERER_VERSION``. A subtitle color change therefore re-renders without touching
framing, and an unchanged re-run reuses every item. QA results are cached inside the item
directory per QA configuration.
"""

from __future__ import annotations

import logging
import os
import shutil
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import Field

from clipper.audio.wav import read_span, wav_info
from clipper.config import AppConfig
from clipper.errors import ClipperError, ConfigError
from clipper.media.ffmpeg import Tools, find_tools
from clipper.media.ingest import audio_path
from clipper.pipeline.stage import RunContext, Stage, StageOutput
from clipper.qa.checks import (
    QA_VERSION,
    QAInputs,
    ShotRef,
    boundary_checks,
    cut_off_check,
    run_checks,
)
from clipper.qa.repair import RepairPlan, plan_clip_repair, plan_item_repair
from clipper.render.audio import loudnorm_filter, measure_segment, remux_audio
from clipper.render.encode import (
    EncodeJob,
    frame_count,
    output_fps,
    render_clip,
    source_color_matrix,
)
from clipper.render.framing import FRAMING_FILE, render_clips
from clipper.render.subtitles import build_ass, build_srt, build_vtt, chunk_captions
from clipper.schemas.common import Model, fmt_ts
from clipper.schemas.edl import (
    EDL,
    ClipEDL,
    FramingPlan,
    FramingSet,
    RenderSpec,
    SubtitleStyle,
    TitleOverlay,
)
from clipper.schemas.qa import QACheck, QAReport, RepairAction
from clipper.schemas.transcript import Transcript, Word
from clipper.schemas.visual import SceneAnalysis, VisualAnalysis
from clipper.storage.io import (
    canonical_json,
    read_model,
    sha256_file,
    sha256_text,
    write_json,
    write_model,
)
from clipper.storage.workspace import aspect_slug

log = logging.getLogger(__name__)

RENDERER_VERSION = "4"  # 4: titles shrink to fit the safe width instead of overflowing
EDL_FINAL = "edl_final.json"
CACHE_DIR = "render_cache"
ITEM_FILE = "item.json"
VIDEO_FILE = "clip.mp4"
ASS_FILE = "captions.ass"
SRT_FILE = "captions.srt"
VTT_FILE = "captions.vtt"
METADATA_FILE = "metadata.json"


class ItemRecord(Model):
    """Cache record of one rendered clip x aspect."""

    item_hash: str
    clip_id: str
    aspect: str
    clip_start: float
    clip_end: float
    spec: RenderSpec
    frames: int
    render_s: float
    realtime_factor: float
    created_at: datetime
    derived_from: str | None = None
    notes: list[str] = Field(default_factory=list)


@dataclass
class Env:
    ctx: RunContext
    cfg: AppConfig
    tools: Tools
    job_dir: Path
    cache_root: Path
    framing: FramingSet
    fps: float
    color_matrix: str
    transcript: list[Word]
    language: str
    shots: list[tuple[float, float, str]]
    qa_key: str
    music_sha: str | None
    wav: Path
    stats: dict[str, Any] = field(default_factory=dict)


@dataclass
class ItemResult:
    aspect: str
    record: ItemRecord
    dir: Path
    report: QAReport | None


# ---------------------------------------------------------------- helpers


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _resolve_music(cfg: AppConfig) -> tuple[Path | None, str | None]:
    music = cfg.render.music
    if music is None:
        return None, None
    path = Path(music.path).expanduser().resolve()
    if not path.is_file():
        raise ConfigError(f"render.music.path not found: {path}")
    return path, sha256_file(path)


def subtitle_style(cfg: AppConfig, aspect: str) -> SubtitleStyle:
    w, h = cfg.render.sizes[aspect]
    return cfg.render.subtitles_landscape if w > h else cfg.render.subtitles


def build_spec(
    cfg: AppConfig, clip: ClipEDL, aspect: str, plan: FramingPlan | None, fps: float
) -> RenderSpec:
    rc = cfg.render
    w, h = rc.sizes[aspect]
    style = subtitle_style(cfg, aspect)
    title = None
    text = (clip.title or clip.hook_text).strip()
    if rc.title_overlay and text:
        title = TitleOverlay(
            text=text,
            duration=min(rc.title_duration, clip.end - clip.start),
            position="middle" if style.position == "top" else "top",
            font=style.font,
        )
    return RenderSpec(
        aspect=aspect,
        width=w,
        height=h,
        fps=fps,
        framing=plan,
        subtitles=style,
        title=title,
        speaker_labels=rc.speaker_labels,
        music=rc.music,
        export=rc.export,
    )


def item_hash(env: Env, clip: ClipEDL, spec: RenderSpec, salt: str = "") -> str:
    payload = {
        "renderer": RENDERER_VERSION,
        "source": env.ctx.source.sha256,
        "color_matrix": env.color_matrix,
        "clip": {
            "start": clip.start,
            "end": clip.end,
            "words": [w.model_dump(mode="json") for w in clip.words],
            "speakers": [[s.label, s.display_name] for s in clip.speakers],
        },
        "spec": spec.model_dump(mode="json", exclude={"output", "qa_passed", "qa_issues"}),
        "music": env.music_sha,
        "background": env.cfg.render.fit_background,
        "salt": salt,
    }
    return sha256_text(canonical_json(payload))


def _passes(checks: Sequence[QACheck], name: str) -> bool:
    return all(c.passed for c in checks if c.name == name)


# ---------------------------------------------------------------- items


def _write_captions(env: Env, clip: ClipEDL, spec: RenderSpec, out: Path) -> bool:
    duration = clip.end - clip.start
    caps = chunk_captions(clip.words, spec.subtitles, spec.width, spec.height, duration)
    names = (
        {s.label: s.display_name for s in clip.speakers if s.display_name}
        if spec.speaker_labels
        else None
    )
    splits = [
        (s.start, s.end)
        for s in (spec.framing.segments if spec.framing else [])
        if s.layout == "split"
    ]
    ass = build_ass(
        caps,
        spec.subtitles,
        spec.width,
        spec.height,
        title=spec.title,
        duration=duration,
        speaker_names=names,
        center_spans=splits,
    )
    (out / ASS_FILE).write_text(ass, encoding="utf-8")
    (out / SRT_FILE).write_text(build_srt(caps), encoding="utf-8")
    (out / VTT_FILE).write_text(build_vtt(caps), encoding="utf-8")
    return spec.subtitles.enabled or spec.title is not None


def ensure_item(
    env: Env, clip: ClipEDL, spec: RenderSpec, salt: str = ""
) -> tuple[ItemRecord, Path]:
    h = item_hash(env, clip, spec, salt)
    final = env.cache_root / h[:24]
    if (final / ITEM_FILE).is_file() and (final / VIDEO_FILE).is_file():
        env.stats["cached"] = env.stats.get("cached", 0) + 1
        return read_model(final / ITEM_FILE, ItemRecord), final
    tmp = env.cache_root / f".tmp-{h[:16]}-{uuid.uuid4().hex[:8]}"
    tmp.mkdir(parents=True)
    try:
        burn = _write_captions(env, clip, spec, tmp)
        duration = clip.end - clip.start
        measured = measure_segment(env.tools, Path(env.ctx.source.path), clip.start, duration)
        plan = spec.framing or _plain_plan(clip, spec)
        music_path, _ = _resolve_music(env.cfg)
        job = EncodeJob(
            source=Path(env.ctx.source.path),
            src_size=(env.ctx.source.width, env.ctx.source.height),
            color_matrix=env.color_matrix,
            start=clip.start,
            duration=duration,
            fps=spec.fps,
            plan=plan,
            export=spec.export,
            workdir=tmp,
            output_name=VIDEO_FILE,
            ass_name=ASS_FILE if burn else None,
            fonts_dir=spec.subtitles.fonts_dir,
            background=env.cfg.render.fit_background,
            audio_filter=loudnorm_filter(measured, spec.export),
            music=spec.music,
            music_path=music_path,
        )
        stats = render_clip(env.tools, job)
        notes = []
        if measured.silent:
            notes.append("source segment is silent: loudness normalization skipped")
        if stats.padded_frames > 1:
            notes.append(f"source ended early: last frame repeated {stats.padded_frames}x")
        record = ItemRecord(
            item_hash=h,
            clip_id=clip.clip_id,
            aspect=spec.aspect,
            clip_start=clip.start,
            clip_end=clip.end,
            spec=spec,
            frames=stats.frames,
            render_s=round(stats.seconds, 3),
            realtime_factor=round(duration / stats.seconds, 3) if stats.seconds else 0.0,
            created_at=datetime.now(UTC),
            notes=notes,
        )
        write_model(tmp / ITEM_FILE, record)
        _commit(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    env.stats["rendered"] = env.stats.get("rendered", 0) + 1
    log.info(
        "rendered %s %s in %.1fs (%.2fx realtime, %d frames)",
        clip.clip_id,
        spec.aspect,
        record.render_s,
        record.realtime_factor,
        record.frames,
    )
    return record, final


def _plain_plan(clip: ClipEDL, spec: RenderSpec) -> FramingPlan:
    from clipper.schemas.edl import LayoutSegment

    return FramingPlan(
        clip_id=clip.clip_id,
        aspect=spec.aspect,
        width=spec.width,
        height=spec.height,
        method="preserve",
        subject_coverage=1.0,
        segments=[
            LayoutSegment(
                start=0.0, end=clip.end - clip.start, layout="fit", reason="no framing plan"
            )
        ],
    )


def _commit(tmp: Path, final: Path) -> None:
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)


def ensure_remux(env: Env, base: ItemRecord, base_dir: Path) -> tuple[ItemRecord, Path]:
    h = sha256_text(
        canonical_json(
            {
                "base": base.item_hash,
                "remux": RENDERER_VERSION,
                "export": base.spec.export.model_dump(mode="json"),
            }
        )
    )
    final = env.cache_root / h[:24]
    if (final / ITEM_FILE).is_file():
        return read_model(final / ITEM_FILE, ItemRecord), final
    tmp = env.cache_root / f".tmp-{h[:16]}-{uuid.uuid4().hex[:8]}"
    tmp.mkdir(parents=True)
    try:
        t0 = time.perf_counter()
        for name in (ASS_FILE, SRT_FILE, VTT_FILE):
            if (base_dir / name).is_file():
                _link(base_dir / name, tmp / name)
        measured = remux_audio(env.tools, base_dir / VIDEO_FILE, tmp / VIDEO_FILE, base.spec.export)
        record = base.model_copy(
            update={
                "item_hash": h,
                "derived_from": base.item_hash,
                "render_s": round(time.perf_counter() - t0, 3),
                "created_at": datetime.now(UTC),
                "notes": [*base.notes, f"audio re-normalized from {measured.integrated:.1f} LUFS"],
            }
        )
        write_model(tmp / ITEM_FILE, record)
        _commit(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return record, final


def item_qa(env: Env, clip: ClipEDL, record: ItemRecord, d: Path) -> QAReport:
    path = d / f"qa-{env.qa_key[:16]}.json"
    if path.is_file():
        return read_model(path, QAReport)
    shots = [
        ShotRef(max(0.0, s - clip.start), min(clip.end, e) - clip.start, t)
        for s, e, t in env.shots
        if e > clip.start and s < clip.end
    ]
    qi = QAInputs(
        tools=env.tools,
        cfg=env.cfg,
        clip=clip,
        spec=record.spec,
        video=d / VIDEO_FILE,
        ass_path=d / ASS_FILE if record.spec.subtitles.enabled else None,
        transcript_words=env.transcript,
        shots=shots,
        language=env.language,
    )
    t0 = time.perf_counter()
    report = run_checks(qi)
    log.info(
        "QA %s %s: %s in %.1fs",
        clip.clip_id,
        record.spec.aspect,
        "pass" if report.passed else "FAIL " + ",".join(c.name for c in report.failed),
        time.perf_counter() - t0,
    )
    write_model(path, report)
    return report


def preflight(env: Env, clip: ClipEDL) -> list[QACheck]:
    """Boundary + cut-off checks on the EDL and source audio (before any render)."""
    checks = boundary_checks(clip, env.transcript)
    info = wav_info(env.wav)
    rate = info.sample_rate
    start = max(0, round(clip.start * rate))
    samples = read_span(env.wav, start, round((clip.end - clip.start) * rate))
    checks.append(cut_off_check(samples, rate, clip.words, clip.end - clip.start))
    return checks


# ---------------------------------------------------------------- stage


class RenderStage(Stage):
    name = "render"
    version = "2"  # bump when QA repair planning changes (item caches stay valid)
    scope = "job"
    deps = ("framing", "edl", "ingest", "transcribe", "visual", "scenes")
    description = "render clips (one encode), QA, targeted repair, publish exports"

    def config_slice(self, ctx: RunContext) -> Any:
        rc = ctx.cfg.render
        _, music_sha = _resolve_music(ctx.cfg)
        return {
            "renderer": RENDERER_VERSION,
            "qa_version": QA_VERSION,
            "aspects": rc.aspects,
            "sizes": {a: list(rc.sizes[a]) for a in rc.aspects},
            "fps": output_fps(rc.fps, ctx.source.fps),
            "pad": [rc.pad_start, rc.pad_end],
            "subtitles": rc.subtitles,
            "subtitles_landscape": rc.subtitles_landscape,
            "title_overlay": rc.title_overlay,
            "title_duration": rc.title_duration,
            "speaker_labels": rc.speaker_labels,
            "music": rc.music,
            "music_sha": music_sha,
            "export": rc.export,
            "fit_background": rc.fit_background,
            "sidecar_subtitles": rc.sidecar_subtitles,
            "qa": ctx.cfg.qa,
            "asr_language": ctx.cfg.asr.language,
            "require_approval": ctx.cfg.review.require_approval,
        }

    def run(
        self, ctx: RunContext, inputs: Mapping[str, StageOutput], out_dir: Path
    ) -> dict[str, Any]:
        cfg = ctx.cfg
        _, job_dir = ctx.owner("job")
        edl = inputs["edl"].load("edl.json", EDL)
        framing = inputs["framing"].load(FRAMING_FILE, FramingSet)
        tools = find_tools(cfg.tools)
        transcript, language, transcript_fp = self._transcript(inputs["transcribe"])
        shots, visual_fp = self._shots(inputs["visual"], inputs["scenes"])
        _, music_sha = _resolve_music(cfg)
        qa_key = sha256_text(
            canonical_json(
                {
                    "qa": cfg.qa.model_dump(mode="json"),
                    "version": QA_VERSION,
                    "transcript": transcript_fp,
                    "visual": visual_fp,
                    "language": language,
                    "asr_language": cfg.asr.language,
                }
            )
        )
        env = Env(
            ctx=ctx,
            cfg=cfg,
            tools=tools,
            job_dir=job_dir,
            cache_root=job_dir / CACHE_DIR,
            framing=framing,
            fps=output_fps(cfg.render.fps, ctx.source.fps),
            color_matrix=source_color_matrix(tools, Path(ctx.source.path), ctx.source.height),
            transcript=transcript,
            language=language,
            shots=shots,
            qa_key=qa_key,
            music_sha=music_sha,
            wav=audio_path(inputs["ingest"]),
        )
        env.cache_root.mkdir(parents=True, exist_ok=True)
        selected = {c.clip_id for c in render_clips(ctx, edl)}
        final_clips: list[ClipEDL] = []
        items_out: list[dict[str, Any]] = []
        exports = ctx.ws.exports_dir(ctx.job.job_id) if ctx.job else job_dir / "exports"
        published: set[str] = set()
        for clip in edl.clips:
            if clip.clip_id not in selected:
                final_clips.append(clip)
                continue
            final_clip, results, clip_repairs = self._process_clip(env, clip)
            folder = exports / f"{clip.rank:02d}_{clip.clip_id}"
            published.add(folder.name)
            renders = []
            for res in results:
                slug = aspect_slug(res.aspect)
                rel = Path("exports") / folder.name / f"{slug}.mp4"
                _link(res.dir / VIDEO_FILE, job_dir / rel)
                _link(res.dir / ASS_FILE, folder / f"{slug}.ass")
                for src_name, ext in ((SRT_FILE, "srt"), (VTT_FILE, "vtt")):
                    target = folder / f"{slug}.{ext}"
                    if cfg.render.sidecar_subtitles:
                        _link(res.dir / src_name, target)
                    elif target.exists():
                        target.unlink()
                report = res.report
                spec = res.record.spec.model_copy(
                    update={
                        "output": rel.as_posix(),
                        "qa_passed": report.passed if report else None,
                        "qa_issues": [
                            f"{c.name} ({c.severity}): {c.message}"
                            for c in report.checks
                            if not c.passed
                        ]
                        if report
                        else [],
                    }
                )
                renders.append(spec)
                if report is not None:
                    report = report.model_copy(update={"output": rel.as_posix()})
                    write_model(out_dir / "qa" / f"{clip.clip_id}_{slug}.json", report)
                items_out.append(
                    {
                        "clip_id": clip.clip_id,
                        "aspect": res.aspect,
                        "item": res.record.item_hash[:24],
                        "render_s": res.record.render_s,
                        "realtime_factor": res.record.realtime_factor,
                        "layouts": [
                            s.layout for s in (spec.framing.segments if spec.framing else [])
                        ],
                        "subject_coverage": spec.framing.subject_coverage if spec.framing else None,
                        "qa_passed": spec.qa_passed,
                        "repairs": [r.action for r in report.repairs] if report else [],
                    }
                )
            done = final_clip.model_copy(update={"renders": renders})
            final_clips.append(done)
            write_json(folder / METADATA_FILE, _metadata(ctx, done, results, clip_repairs))
        self._clean_exports(exports, published)
        write_model(out_dir / EDL_FINAL, edl.model_copy(update={"clips": final_clips}))
        qa_pass = sum(1 for i in items_out if i["qa_passed"])
        return {
            "items": len(items_out),
            "rendered": env.stats.get("rendered", 0),
            "cached": env.stats.get("cached", 0),
            "qa_passed": qa_pass,
            "qa_failed": sum(1 for i in items_out if i["qa_passed"] is False),
            "fps": env.fps,
            "details": items_out,
        }

    # ------------------------------------------------------------ inputs

    @staticmethod
    def _clean_exports(exports: Path, keep: set[str]) -> None:
        """Remove clip folders published by an earlier run that are no longer rendered."""
        if not exports.is_dir():
            return
        for folder in exports.iterdir():
            if folder.is_dir() and folder.name not in keep and (folder / METADATA_FILE).is_file():
                shutil.rmtree(folder, ignore_errors=True)

    @staticmethod
    def _transcript(tr_out: StageOutput) -> tuple[list[Word], str, str]:
        tr = tr_out.load("transcript.json", Transcript)
        return sorted(tr.words, key=lambda w: w.i), tr.language, tr_out.fingerprint

    @staticmethod
    def _shots(
        visual_out: StageOutput, scenes_out: StageOutput
    ) -> tuple[list[tuple[float, float, str]], str]:
        visual = visual_out.load("visual.json", VisualAnalysis)
        scenes = scenes_out.load("scenes.json", SceneAnalysis)
        types = {s.scene: s.shot_type for s in visual.shots}
        shots: list[tuple[float, float, str]] = [
            (sc.start, sc.end, types[sc.i]) for sc in scenes.scenes if sc.i in types
        ]
        return shots, visual_out.fingerprint

    # ------------------------------------------------------------ per clip

    def _process_clip(
        self, env: Env, clip: ClipEDL
    ) -> tuple[ClipEDL, list[ItemResult], list[RepairAction]]:
        cfg = env.cfg
        qa_on = cfg.qa.enabled
        max_rep = cfg.qa.max_repairs
        clip_repairs: list[RepairAction] = []
        attempts = 0
        cur = clip
        if qa_on:
            while attempts < max_rep:
                checks = preflight(env, cur)
                plan = plan_clip_repair(checks, cur, env.transcript, cfg.render, env.fps)
                if plan is None or plan.clip is None:
                    break
                attempts += 1
                after = preflight(env, plan.clip)
                clip_repairs.append(self._action(plan, attempts, _passes(after, plan.issue)))
                log.info("repair %s: %s (%s)", clip.clip_id, plan.action, plan.issue)
                cur = plan.clip
        pending: tuple[int, str] | None = None
        while True:
            results: list[ItemResult] = []
            restart = False
            for aspect in cfg.render.aspects:
                plan_f = env.framing.get(clip.clip_id, aspect)
                if plan_f is None:
                    raise ClipperError(
                        f"no framing plan for clip {clip.clip_id} {aspect}; re-run framing"
                    )
                plan_f = _retime(plan_f, cur, clip)
                spec = build_spec(cfg, cur, aspect, plan_f, env.fps)
                record, d = ensure_item(env, cur, spec)
                report = item_qa(env, cur, record, d) if qa_on else None
                if report is not None and pending is not None:
                    idx, issue = pending
                    clip_repairs[idx] = clip_repairs[idx].model_copy(
                        update={"succeeded": _passes(report.checks, issue)}
                    )
                    pending = None
                item_repairs: list[RepairAction] = []
                item_attempts = 0
                while report is not None and not report.passed and item_attempts < max_rep:
                    cplan = plan_clip_repair(
                        report.checks, cur, env.transcript, cfg.render, env.fps
                    )
                    if cplan is not None and cplan.clip is not None and attempts < max_rep:
                        attempts += 1
                        clip_repairs.append(self._action(cplan, attempts, False))
                        pending = (len(clip_repairs) - 1, cplan.issue)
                        log.info("repair %s: %s (%s)", clip.clip_id, cplan.action, cplan.issue)
                        cur = cplan.clip
                        restart = True
                        break
                    iplan = plan_item_repair(report.checks, spec)
                    if iplan is None or iplan.spec is None:
                        break
                    item_attempts += 1
                    log.info(
                        "repair %s %s: %s (%s)", clip.clip_id, aspect, iplan.action, iplan.issue
                    )
                    if iplan.kind == "remux":
                        record, d = ensure_remux(env, record, d)
                    else:
                        spec = iplan.spec
                        salt = f"reencode-{item_attempts}" if iplan.kind == "reencode" else ""
                        record, d = ensure_item(env, cur, spec, salt)
                    report = item_qa(env, cur, record, d)
                    item_repairs.append(
                        self._action(iplan, item_attempts, _passes(report.checks, iplan.issue))
                    )
                if restart:
                    break
                if report is not None:
                    report = report.model_copy(update={"repairs": [*clip_repairs, *item_repairs]})
                results.append(ItemResult(aspect, record, d, report))
            if not restart:
                return cur, results, clip_repairs

    @staticmethod
    def _action(plan: RepairPlan, attempt: int, ok: bool) -> RepairAction:
        return RepairAction(
            issue=plan.issue,
            action=plan.action,
            attempt=attempt,
            succeeded=ok,
            details=plan.details,
        )


def _retime(plan: FramingPlan, cur: ClipEDL, original: ClipEDL) -> FramingPlan:
    """Shift/clip a framing plan planned for ``original`` onto a repaired clip span."""
    if abs(cur.start - original.start) < 1e-6 and abs(cur.end - original.end) < 1e-6:
        return plan
    shift = cur.start - original.start
    duration = cur.end - cur.start
    segs = []
    for seg in plan.segments:
        s, e = seg.start - shift, seg.end - shift
        if e <= 0 or s >= duration:
            continue
        panels = [
            p.model_copy(update={"path": [k.model_copy(update={"t": k.t - shift}) for k in p.path]})
            for p in seg.panels
        ]
        segs.append(
            seg.model_copy(update={"start": max(0.0, s), "end": min(duration, e), "panels": panels})
        )
    if not segs:
        last = plan.segments[-1]
        segs = [last.model_copy(update={"start": 0.0, "end": duration})]
    segs[0] = segs[0].model_copy(update={"start": 0.0})
    segs[-1] = segs[-1].model_copy(update={"end": duration})
    note = f"retimed for repaired span (shift {shift:+.2f}s, duration {duration:.2f}s)"
    return plan.model_copy(update={"segments": segs, "notes": [*plan.notes, note]})


def _metadata(
    ctx: RunContext,
    clip: ClipEDL,
    results: Sequence[ItemResult],
    clip_repairs: Sequence[RepairAction],
) -> dict[str, Any]:
    renders = []
    for spec, res in zip(clip.renders, results, strict=True):
        report = res.report
        renders.append(
            {
                "aspect": spec.aspect,
                "file": Path(spec.output or "").name,
                "render_spec": spec.model_dump(mode="json"),
                "render_s": res.record.render_s,
                "frames": res.record.frames,
                "qa": None
                if report is None
                else {
                    "passed": report.passed,
                    "errors": [
                        f"{c.name}: {c.message}"
                        for c in report.checks
                        if not c.passed and c.severity == "error"
                    ],
                    "warnings": [
                        f"{c.name}: {c.message}"
                        for c in report.checks
                        if not c.passed and c.severity == "warning"
                    ],
                    "repairs": [r.model_dump(mode="json") for r in report.repairs],
                },
            }
        )
    return {
        "clip_id": clip.clip_id,
        "rank": clip.rank,
        "title": clip.title,
        "hook": clip.hook_text,
        "description": clip.description,
        "hashtags": clip.hashtags,
        "source": {
            "path": ctx.source.path,
            "sha256": ctx.source.sha256,
            "start": clip.start,
            "end": clip.end,
            "content_start": clip.content_start,
            "content_end": clip.content_end,
            "timestamp": f"{fmt_ts(clip.start)} - {fmt_ts(clip.end)}",
        },
        "duration": round(clip.end - clip.start, 3),
        "frames": {r.aspect: frame_count(clip.end - clip.start, r.fps) for r in clip.renders},
        "scores": clip.scores,
        "final_score": clip.final_score,
        "reasons": clip.reasons,
        "evidence": clip.evidence.model_dump(mode="json"),
        "decision_source": clip.decision_source,
        "status": clip.status,
        "clip_repairs": [r.model_dump(mode="json") for r in clip_repairs],
        "renders": renders,
    }
