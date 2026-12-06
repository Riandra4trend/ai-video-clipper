"""Command line interface (run with ``python -m clipper``)."""

from __future__ import annotations

import glob
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from clipper.app import (
    Session,
    analysis_targets,
    cached_output,
    new_session,
    open_session,
    run_until,
)
from clipper.config import load_config, parse_set_options, resolve_aspects
from clipper.errors import ClipperError, QuotaExceededError
from clipper.media.download import is_url
from clipper.pipeline.registry import ALL_STAGES
from clipper.schemas.common import fmt_ts
from clipper.schemas.edl import EDL
from clipper.schemas.job import ClipReview, ManualClip, ReviewFile
from clipper.smart_app_control import explain, find_refusal

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="Local-first, context-aware AI video clipper (vertical 9:16 + horizontal 16:9).",
)
console = Console()
log = logging.getLogger("clipper")


@dataclass
class State:
    config: Path | None = None
    overrides: dict[str, Any] = field(default_factory=dict)


def _state(ctx: typer.Context) -> State:
    obj = ctx.obj
    assert isinstance(obj, State)
    return obj


@app.callback()
def main(
    ctx: typer.Context,
    config: Annotated[Path | None, typer.Option("--config", "-c", help="clipper.yaml path")] = None,
    workspace: Annotated[
        Path | None, typer.Option("--workspace", "-w", help="Workspace directory")
    ] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(console=console, show_path=False, rich_tracebacks=verbose)],
    )
    for noisy in ("httpx", "urllib3", "numba", "matplotlib", "faster_whisper"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    overrides: dict[str, Any] = {}
    if workspace:
        overrides["paths"] = {"workspace": str(workspace)}
    ctx.obj = State(config=config, overrides=overrides)


# ---------------------------------------------------------------- option helpers

AspectOpt = Annotated[
    str | None,
    typer.Option("--aspect", "-a", help="vertical | horizontal | both | square | '9:16,1:1'"),
]
BackendOpt = Annotated[
    str | None,
    typer.Option("--backend", "-b", help="auto | claude-code | codex | command | heuristic"),
]
ModelOpt = Annotated[str | None, typer.Option("--model", "-m", help="Model for the backend")]
SetOpt = Annotated[
    list[str] | None,
    typer.Option(
        "--set",
        help="Config override key.path=value (repeatable), e.g. render.subtitles.template=boxed",
    ),
]


def editorial_overrides(
    *,
    aspect: str | None = None,
    backend: str | None = None,
    model: str | None = None,
    instructions: str | None = None,
    audience: str | None = None,
    platforms: str | None = None,
    min_s: float | None = None,
    max_s: float | None = None,
    target_s: float | None = None,
    clips: int | None = None,
    require_approval: bool | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if aspect:
        out.setdefault("render", {})["aspects"] = resolve_aspects(aspect)
    if backend:
        out.setdefault("reasoning", {})["backend"] = backend
    if model:
        backend_keys = {"claude-code": "claude_code", "codex": "codex", "command": "command"}
        key = backend_keys.get(backend or "")
        if key is None:
            raise ClipperError("--model needs --backend claude-code|codex|command")
        out.setdefault("reasoning", {}).setdefault(key, {})["model"] = model
    profile: dict[str, Any] = {}
    if instructions:
        profile["instructions"] = instructions
    if audience:
        profile["target_audience"] = audience
    if platforms:
        profile["platforms"] = [p.strip() for p in platforms.split(",") if p.strip()]
    duration = {k: v for k, v in (("min", min_s), ("max", max_s), ("target", target_s)) if v}
    if duration:
        profile["clip_duration"] = duration
    if profile:
        out["profile"] = profile
    if clips:
        out.setdefault("discovery", {})["final_count"] = clips
    if require_approval is not None:
        out["review"] = {"require_approval": require_approval}
    return out


def _merge(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    from clipper.config import deep_merge

    return deep_merge(a, b)


def _fail(exc: Exception) -> None:
    if isinstance(exc, QuotaExceededError):
        console.print(
            f"[yellow]Usage limit reached:[/] {exc}\nCompleted reasoning calls are cached; "
            "re-run `python -m clipper resume <job>` after the limit resets."
        )
    else:
        console.print(f"[red]error:[/] {exc}")
        refusal = find_refusal(exc)  # stage errors wrap the refused import
        if refusal is not None:
            console.print(explain([refusal]), markup=False, highlight=False)
    raise typer.Exit(code=1)


# ---------------------------------------------------------------- run / resume


def _print_run_summary(session: Session, target: str) -> None:
    assert session.job is not None
    job_id = session.job.job_id
    console.print(f"\n[bold]Job[/] {job_id}  (workspace {session.ws.root})")
    rank = cached_output(session, "rank")
    if rank is not None:
        from clipper.schemas.candidates import Selection

        funnel = rank.load("selection.json", Selection).funnel
        console.print("Funnel: " + " -> ".join(f"{k} {v}" for k, v in funnel.items()))
    _print_clips(session)
    if target == "render":
        exports = session.ws.exports_dir(job_id)
        console.print(f"\nExports: {exports}")
    console.print(
        f"Review: python -m clipper clips {job_id}   |   report: python -m clipper report {job_id}"
    )


@app.command()
def run(
    ctx: typer.Context,
    video: Annotated[
        str, typer.Argument(help="Video file or URL (YouTube and other sites yt-dlp supports)")
    ],
    profile: Annotated[
        Path | None, typer.Option("--profile", "-p", help="Channel/brand profile YAML")
    ] = None,
    aspect: AspectOpt = None,
    backend: BackendOpt = None,
    model: ModelOpt = None,
    instructions: Annotated[str | None, typer.Option(help="Editorial instructions")] = None,
    audience: Annotated[str | None, typer.Option(help="Target audience")] = None,
    platforms: Annotated[str | None, typer.Option(help="Comma list, e.g. tiktok,youtube")] = None,
    min_s: Annotated[float | None, typer.Option("--min", help="Min clip seconds")] = None,
    max_s: Annotated[float | None, typer.Option("--max", help="Max clip seconds")] = None,
    target_s: Annotated[float | None, typer.Option("--target", help="Ideal clip seconds")] = None,
    clips: Annotated[int | None, typer.Option("--clips", "-n", help="Final clip count")] = None,
    title: Annotated[str | None, typer.Option(help="Video title metadata")] = None,
    meta: Annotated[
        list[str] | None, typer.Option("--meta", help="Video metadata key=value (repeatable)")
    ] = None,
    review: Annotated[
        bool, typer.Option("--review", help="Stop after the EDL for human review")
    ] = False,
    until: Annotated[str | None, typer.Option(help=f"Last stage: {', '.join(ALL_STAGES)}")] = None,
    force: Annotated[list[str] | None, typer.Option(help="Re-run these stages")] = None,
    set_: SetOpt = None,
) -> None:
    """Process a video end-to-end: analysis -> editorial decisions -> renders -> QA."""
    state = _state(ctx)
    try:
        overrides = _merge(
            state.overrides,
            editorial_overrides(
                aspect=aspect,
                backend=backend,
                model=model,
                instructions=instructions,
                audience=audience,
                platforms=platforms,
                min_s=min_s,
                max_s=max_s,
                target_s=target_s,
                clips=clips,
            ),
        )
        overrides = _merge(overrides, parse_set_options(set_ or []))
        cfg = load_config(state.config, profile, overrides)
        metadata: dict[str, Any] = {}
        for item in meta or []:
            key, _, value = item.partition("=")
            if not value:
                raise ClipperError(f"--meta expects key=value, got {item!r}")
            metadata[key.strip()] = value.strip()
        if title:
            metadata["title"] = title
        session = new_session(video, cfg, user_metadata=metadata, force=frozenset(force or []))
        target = until or ("edl" if review else "render")
        try:
            run_until(session, target)
            _print_run_summary(session, target)
        finally:
            session.close()
    except ClipperError as exc:
        _fail(exc)


@app.command()
def resume(
    ctx: typer.Context,
    job: Annotated[str, typer.Argument(help="Job id, unique prefix or 'latest'")],
    aspect: AspectOpt = None,
    backend: BackendOpt = None,
    model: ModelOpt = None,
    instructions: Annotated[str | None, typer.Option()] = None,
    audience: Annotated[str | None, typer.Option()] = None,
    platforms: Annotated[str | None, typer.Option()] = None,
    min_s: Annotated[float | None, typer.Option("--min")] = None,
    max_s: Annotated[float | None, typer.Option("--max")] = None,
    target_s: Annotated[float | None, typer.Option("--target")] = None,
    clips: Annotated[int | None, typer.Option("--clips", "-n")] = None,
    require_approval: Annotated[
        bool | None,
        typer.Option("--require-approval/--no-require-approval", help="Render approved only"),
    ] = None,
    until: Annotated[str | None, typer.Option()] = None,
    force: Annotated[list[str] | None, typer.Option()] = None,
    set_: SetOpt = None,
) -> None:
    """Continue or re-run a job with its saved config plus overrides (only affected stages run)."""
    state = _state(ctx)
    try:
        base = load_config(state.config, None, state.overrides)
        overrides = editorial_overrides(
            aspect=aspect,
            backend=backend,
            model=model,
            instructions=instructions,
            audience=audience,
            platforms=platforms,
            min_s=min_s,
            max_s=max_s,
            target_s=target_s,
            clips=clips,
            require_approval=require_approval,
        )
        overrides = _merge(overrides, parse_set_options(set_ or []))
        session = open_session(base, job, overrides, frozenset(force or []))
        target = until or "render"
        try:
            plan = session.pipeline.plan([target])
            todo = [p.stage for p in plan if not p.cached]
            console.print("Stages to run: " + (", ".join(todo) if todo else "none (all cached)"))
            run_until(session, target)
            _print_run_summary(session, target)
        finally:
            session.close()
    except ClipperError as exc:
        _fail(exc)


@app.command()
def render(
    ctx: typer.Context,
    job: Annotated[str, typer.Argument()],
    aspect: AspectOpt = None,
    require_approval: Annotated[
        bool | None, typer.Option("--require-approval/--no-require-approval")
    ] = None,
    set_: SetOpt = None,
) -> None:
    """Render (or re-render) a job's clips, e.g. after review, to add an aspect ratio or to
    restyle subtitles (``--set render.subtitles.template=boxed``)."""
    resume(
        ctx,
        job,
        aspect=aspect,
        require_approval=require_approval,
        until="render",
        backend=None,
        model=None,
        instructions=None,
        audience=None,
        platforms=None,
        min_s=None,
        max_s=None,
        target_s=None,
        clips=None,
        force=None,
        set_=set_,
    )


@app.command()
def analyze(
    ctx: typer.Context,
    video: Annotated[str, typer.Argument(help="Video file or URL")],
    backend: BackendOpt = None,
    model: ModelOpt = None,
) -> None:
    """Run evidence extraction + context engine only (no editorial job)."""
    state = _state(ctx)
    try:
        cfg = load_config(
            state.config,
            None,
            _merge(state.overrides, editorial_overrides(backend=backend, model=model)),
        )
        session = new_session(video, cfg, with_job=False)
        try:
            outputs = {}
            for target in analysis_targets():
                outputs[target] = session.pipeline.ensure(target)
            table = Table("stage", "cached", "seconds", "metrics")
            for name, out in outputs.items():
                table.add_row(
                    name,
                    "yes" if out.cache_hit else "no",
                    f"{out.manifest.duration_s:.1f}",
                    ", ".join(f"{k}={v}" for k, v in list(out.manifest.metrics.items())[:6]),
                )
            console.print(table)
            from clipper.schemas.context import GlobalContext

            g = outputs["semantic"].load("global.json", GlobalContext)
            console.print(f"\n[bold]{g.content_type}[/] - {g.summary}")
            for t in g.topics:
                console.print(f"  {t.id} {t.title} [{t.sentence_start}-{t.sentence_end - 1}]")
        finally:
            session.close()
    except ClipperError as exc:
        _fail(exc)


# ---------------------------------------------------------------- inspection


@app.command()
def jobs(ctx: typer.Context) -> None:
    """List jobs in the workspace."""
    from clipper.pipeline.factory import open_workspace

    cfg = load_config(_state(ctx).config, None, _state(ctx).overrides)
    ws = open_workspace(cfg)
    table = Table("job", "source", "duration", "updated")
    for row in ws.db.list_jobs():
        table.add_row(
            row["job_id"],
            Path(row["path"]).name,
            fmt_ts(row["duration"] or 0),
            row["updated_at"][:19],
        )
    console.print(table)
    ws.close()


@app.command()
def status(ctx: typer.Context, job: Annotated[str, typer.Argument()] = "latest") -> None:
    """Show which stages are cached for the job's current configuration."""
    state = _state(ctx)
    try:
        session = open_session(load_config(state.config, None, state.overrides), job)
    except ClipperError as exc:
        _fail(exc)
        return
    table = Table("stage", "scope", "fingerprint", "state", "dir")
    for p in session.pipeline.plan(["render"]):
        table.add_row(
            p.stage,
            p.scope,
            p.fingerprint[:10],
            "[green]cached[/]" if p.cached else "pending",
            str(p.dir.relative_to(session.ws.root)),
        )
    console.print(table)
    session.close()


def _load_edl(session: Session) -> EDL | None:
    out = cached_output(session, "edl")
    return out.load("edl.json", EDL) if out else None


def _print_clips(session: Session, show_all: bool = False) -> None:
    """Ranked clips with the human review applied: final EDL values (edited bounds and titles,
    manual clips) when the EDL is current; otherwise the ranking plus the recorded decisions,
    which take effect on the next `resume`/`render`."""
    from clipper.schemas.candidates import Selection, VerificationSet

    rank = cached_output(session, "rank")
    verify = cached_output(session, "verify")
    if rank is None or verify is None:
        console.print("No ranking yet for this configuration (run `resume`).")
        return
    selection = rank.load("selection.json", Selection)
    verifs = {
        v.candidate_id: v for v in verify.load("verification.json", VerificationSet).verifications
    }
    edl = _load_edl(session)
    final = {c.clip_id: c for c in edl.clips} if edl else {}
    review = session.ws.load_review(session.job.job_id) if session.job else ReviewFile()

    def span(t0: float, t1: float) -> tuple[str, str]:
        return fmt_ts(t0), f"{t1 - t0:.0f}s"

    table = Table("rank", "clip", "status", "score", "time", "dur", "title / reason")
    for c in selection.clips:
        if c.status == "rejected" and not show_all:
            continue
        v = verifs.get(c.candidate_id)
        e = final.get(c.clip_id)
        state: str
        if e:
            state, label, cells = e.status, e.title, span(e.content_start, e.content_end)
        else:
            entry = review.clips.get(c.clip_id)
            state = f"{c.status} ({entry.decision})" if entry and entry.decision else c.status
            label, cells = (v.title, span(v.start, v.end)) if v else ("", ("-", "-"))
        if c.rejection_codes:
            label += f"  [red]{', '.join(c.rejection_codes)}[/]"
        table.add_row(str(c.rank), c.clip_id, state, f"{c.final_score:.2f}", *cells, label)
    for m in review.manual:
        e = final.get(m.clip_id)
        if e:
            cells = span(e.content_start, e.content_end)
            table.add_row(str(e.rank), m.clip_id, f"{e.status} (manual)", "-", *cells, e.title)
        else:  # manual clips are approved unless a review decision says otherwise
            entry = review.clips.get(m.clip_id)
            decision = entry.decision if entry and entry.decision else "approve"
            cells = span(m.start, m.end)
            table.add_row("-", m.clip_id, f"manual ({decision})", "-", *cells, m.title or "")
    console.print(table)
    if edl is None and session.job and (review.clips or review.manual):
        console.print(
            "[yellow]review.json is newer than the EDL: `python -m clipper resume "
            f"{session.job.job_id} --until edl` (or `render`) applies it.[/]"
        )


@app.command()
def clips(
    ctx: typer.Context,
    job: Annotated[str, typer.Argument()] = "latest",
    show_all: Annotated[bool, typer.Option("--all", help="Include rejected candidates")] = False,
) -> None:
    """List ranked clips with status, scores and reasons."""
    state = _state(ctx)
    try:
        session = open_session(load_config(state.config, None, state.overrides), job)
    except ClipperError as exc:
        _fail(exc)
        return
    _print_clips(session, show_all)
    session.close()


@app.command()
def show(
    ctx: typer.Context,
    job: Annotated[str, typer.Argument()],
    clip: Annotated[str, typer.Argument()],
) -> None:
    """Show one clip's decision trail: transcript, scores, reasons, evidence, renders."""
    from clipper.schemas.candidates import VerificationSet

    state = _state(ctx)
    try:
        session = open_session(load_config(state.config, None, state.overrides), job)
    except ClipperError as exc:
        _fail(exc)
        return
    verify = cached_output(session, "verify")
    v = None
    if verify:
        v = next(
            (
                x
                for x in verify.load("verification.json", VerificationSet).verifications
                if x.candidate_id == clip
            ),
            None,
        )
    edl = _load_edl(session)
    entry = next((c for c in edl.clips if c.clip_id == clip), None) if edl else None
    if v is None and entry is None:
        console.print(f"clip {clip} not found")
        session.close()
        raise typer.Exit(1)
    if v:
        console.print(
            f"[bold]{v.title}[/]  ({v.decision_source}, verdict {v.verdict}, "
            f"confidence {v.confidence:.2f}, expansions {v.expansions})"
        )
        console.print(
            f"{fmt_ts(v.start)} - {fmt_ts(v.end)}  sentences [{v.sentence_start}-"
            f"{v.sentence_end - 1}]  hook: {v.hook_text!r}"
        )
        console.print(
            "scores: " + ", ".join(f"{k}={getattr(v.scores, k):.1f}" for k in v.scores.model_fields)
        )
        for r in v.reasons:
            console.print(f"  - {r}")
        if v.rejection_codes:
            console.print(f"[red]rejection: {', '.join(v.rejection_codes)}[/]")
        if v.context_dependencies:
            console.print("depends on: " + "; ".join(v.context_dependencies))
    if entry:
        console.print(
            f"\nEDL ({entry.decision_source}) [bold]{entry.title}[/]\nstatus {entry.status}; "
            f"padded {fmt_ts(entry.start)}-{fmt_ts(entry.end)}; speakers "
            + ", ".join(f"{s.display_name or s.label} {s.share:.0%}" for s in entry.speakers)
        )
        console.print(f"[dim]{entry.transcript}[/]")
        console.print(f"evidence: {entry.evidence.model_dump()}")
    session.close()


# ---------------------------------------------------------------- review


def _update_review(ctx: typer.Context, job: str, fn: Any) -> None:
    state = _state(ctx)
    from clipper.pipeline.factory import open_workspace

    cfg = load_config(state.config, None, state.overrides)
    ws = open_workspace(cfg)
    try:
        job_id = ws.resolve_job_id(job)
        review = ws.load_review(job_id)
        fn(review)
        ws.save_review(job_id, review)
        console.print(f"review.json updated for {job_id}; run `python -m clipper render {job_id}`")
    except ClipperError as exc:
        _fail(exc)
    finally:
        ws.close()


@app.command()
def approve(
    ctx: typer.Context,
    job: Annotated[str, typer.Argument()],
    clip_ids: Annotated[list[str], typer.Argument()],
) -> None:
    """Approve clips (they render even when --require-approval is set)."""

    def apply(review: Any) -> None:
        for cid in clip_ids:
            entry = review.clips.get(cid, ClipReview())
            review.clips[cid] = entry.model_copy(update={"decision": "approve"})

    _update_review(ctx, job, apply)


@app.command()
def reject(
    ctx: typer.Context,
    job: Annotated[str, typer.Argument()],
    clip_ids: Annotated[list[str], typer.Argument()],
) -> None:
    """Reject clips (they will not be rendered)."""

    def apply(review: Any) -> None:
        for cid in clip_ids:
            entry = review.clips.get(cid, ClipReview())
            review.clips[cid] = entry.model_copy(update={"decision": "reject"})

    _update_review(ctx, job, apply)


@app.command()
def edit(
    ctx: typer.Context,
    job: Annotated[str, typer.Argument()],
    clip: Annotated[str, typer.Argument()],
    start: Annotated[float | None, typer.Option(help="New start (source seconds)")] = None,
    end: Annotated[float | None, typer.Option(help="New end (source seconds)")] = None,
    title: Annotated[str | None, typer.Option()] = None,
    hook: Annotated[str | None, typer.Option(help="On-screen hook text ('' to clear)")] = None,
    layout: Annotated[
        list[str] | None, typer.Option(help="Per-aspect layout, e.g. 9:16=fit (repeatable)")
    ] = None,
    notes: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Edit a clip's boundaries, title, hook or layout before rendering."""

    def apply(review: Any) -> None:
        entry: ClipReview = review.clips.get(clip, ClipReview())
        update: dict[str, Any] = {}
        if start is not None:
            update["start"] = start
        if end is not None:
            update["end"] = end
        if title is not None:
            update["title"] = title
        if hook is not None:
            update["hook_text"] = hook
        if notes is not None:
            update["notes"] = notes
        if layout:
            layouts: dict[str, str] = dict(entry.layouts)
            for item in layout:
                aspect, _, kind = item.partition("=")
                if kind not in {"crop", "split", "fit", "full"}:
                    raise ClipperError(f"layout must be crop|split|fit|full, got {kind!r}")
                layouts[aspect] = kind
            update["layouts"] = layouts
        review.clips[clip] = ClipReview.model_validate({**entry.model_dump(), **update})

    _update_review(ctx, job, apply)


@app.command("add-clip")
def add_clip(
    ctx: typer.Context,
    job: Annotated[str, typer.Argument()],
    start: Annotated[float, typer.Option(help="Start (source seconds)")],
    end: Annotated[float, typer.Option(help="End (source seconds)")],
    title: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Add a human-chosen clip (snapped to word boundaries, approved)."""

    def apply(review: Any) -> None:
        clip_id = f"m{len(review.manual) + 1:02d}"
        review.manual.append(ManualClip(clip_id=clip_id, start=start, end=end, title=title))
        console.print(f"added manual clip {clip_id}")

    _update_review(ctx, job, apply)


# ---------------------------------------------------------------- reports / tools


@app.command("youtube-setup")
def youtube_setup(
    ctx: typer.Context,
    client_file: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
) -> None:
    """Install a Desktop OAuth client locally; sign in through the studio afterwards."""
    from clipper.web.service import Studio
    from clipper.web.youtube import YouTube

    state = _state(ctx)
    try:
        youtube = YouTube(Studio(load_config(state.config, None, state.overrides)))
        youtube.install_client(client_file)
    except (ValueError, OSError) as exc:
        _fail(exc)
        return
    console.print("OAuth client terpasang. Jalankan studio, lalu Hubungkan @dapetmomen.")


@app.command()
def serve(
    ctx: typer.Context,
    port: Annotated[int, typer.Option(min=1024, max=65535, help="Local UI port")] = 8765,
) -> None:
    """Open the local browser UI: YouTube -> moments -> feedback -> downloads."""
    import uvicorn

    from clipper.web.api import create_app

    state = _state(ctx)
    cfg = load_config(state.config, None, state.overrides)
    console.print(f"[bold]Clipper Studio[/]  http://127.0.0.1:{port}")
    uvicorn.run(create_app(cfg), host="127.0.0.1", port=port, access_log=False)


@app.command()
def report(
    ctx: typer.Context,
    job: Annotated[str, typer.Argument()] = "latest",
    html: Annotated[bool, typer.Option("--html/--no-html", help="Write review.html")] = True,
) -> None:
    """Usage, cost, cache and resource report (+ static HTML review page)."""
    from clipper.reporting.report import build_report, print_report, write_html_review

    state = _state(ctx)
    try:
        session = open_session(load_config(state.config, None, state.overrides), job)
    except ClipperError as exc:
        _fail(exc)
        return
    try:
        rep = build_report(session)
        print_report(console, rep)
        if html:
            path = write_html_review(session, rep)
            console.print(f"\nHTML review page: {path}")
    finally:
        session.close()


@app.command()
def doctor(
    ctx: typer.Context,
    probe: Annotated[bool, typer.Option(help="Make one tiny real call per logged-in CLI")] = False,
) -> None:
    """Check FFmpeg, GPU, model cache and agent CLI logins."""
    from clipper.doctor import run_doctor

    cfg = load_config(_state(ctx).config, None, _state(ctx).overrides)
    table = Table("check", "ok", "detail")
    for check in run_doctor(cfg, probe=probe):
        table.add_row(check.name, "[green]yes[/]" if check.ok else "[red]no[/]", check.detail)
    console.print(table)


@app.command()
def batch(
    ctx: typer.Context,
    inputs: Annotated[list[str], typer.Argument(help="Video files, glob patterns or URLs")],
    profile: Annotated[Path | None, typer.Option("--profile", "-p")] = None,
    aspect: AspectOpt = None,
    backend: BackendOpt = None,
    model: ModelOpt = None,
    review: Annotated[bool, typer.Option("--review")] = False,
    set_: SetOpt = None,
) -> None:
    """Process many videos sequentially (continues past failures)."""
    state = _state(ctx)
    try:
        set_overrides = parse_set_options(set_ or [])
    except ClipperError as exc:
        _fail(exc)
        return
    videos: list[str] = []
    for pattern in inputs:
        if is_url(pattern):
            videos.append(pattern)
            continue
        matches = sorted(glob.glob(pattern)) or [pattern]  # noqa: PTH207
        videos.extend(m for m in matches if Path(m).is_file())
    videos = list(dict.fromkeys(videos))  # in the given order, once each
    if not videos:
        _fail(ClipperError("no input videos found"))
    cfg = load_config(
        state.config,
        profile,
        _merge(
            _merge(
                state.overrides,
                editorial_overrides(aspect=aspect, backend=backend, model=model),
            ),
            set_overrides,
        ),
    )
    table = Table("video", "job", "result")
    for video in videos:
        name = video if is_url(video) else Path(video).name
        console.rule(name)
        try:
            session = new_session(video, cfg)
            try:
                run_until(session, "edl" if review else "render")
                assert session.job is not None
                edl = _load_edl(session)
                n = len(edl.clips) if edl else 0
                table.add_row(name, session.job.job_id, f"ok ({n} clips)")
            finally:
                session.close()
        except QuotaExceededError as exc:
            table.add_row(name, "-", f"[yellow]stopped: usage limit[/] {exc}")
            break
        except ClipperError as exc:
            table.add_row(name, "-", f"[red]failed[/] {exc}")
    console.print(table)


@app.command("eval")
def evaluate(
    ctx: typer.Context,
    dataset: Annotated[Path, typer.Argument(help="Benchmark dataset YAML")],
    out: Annotated[Path | None, typer.Option(help="Write results JSON here")] = None,
) -> None:
    """Benchmark clip selection against human-reviewed reference clips."""
    from clipper.evaluation.benchmark import print_results, run_benchmark

    state = _state(ctx)
    try:
        results = run_benchmark(dataset, state.config, state.overrides)
    except ClipperError as exc:
        _fail(exc)
        return
    print_results(console, results)
    if out:
        out.write_text(results.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"results written to {out}")
