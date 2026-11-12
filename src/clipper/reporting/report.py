"""Job reports: processing time, cache hit rates, LLM usage/context size, hardware use,
clip outcomes and resources per delivered clip; plus a static HTML review page."""

from __future__ import annotations

import html
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from clipper.app import Session, cached_output
from clipper.pipeline.stage import StageOutput
from clipper.schemas.candidates import Selection, VerificationSet
from clipper.schemas.common import Model, fmt_ts
from clipper.schemas.edl import EDL
from clipper.schemas.visual import Keyframe, SceneAnalysis
from clipper.storage.io import write_model


class StageLine(Model):
    stage: str
    scope: str
    cached_now: bool
    compute_s: float | None
    cpu_avg: float | None = None
    rss_mb_max: float | None = None
    gpu_util_avg: float | None = None
    gpu_mem_mb_max: float | None = None


class TaskUsage(Model):
    task: str
    calls: int = 0
    cache_hits: int = 0
    attempts: int = 0
    failures: int = 0
    prompt_chars: int = 0
    est_prompt_tokens: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cost_usd_estimate: float = 0.0
    seconds: float = 0.0


class ClipLine(Model):
    clip_id: str
    rank: int
    status: str
    title: str
    start: float
    end: float
    final_score: float
    decision_source: str
    outputs: dict[str, str]
    qa: dict[str, bool | None]
    qa_issues: list[str]


class JobReport(Model):
    job_id: str
    source_path: str
    source_duration: float
    backend: str
    stages: list[StageLine]
    compute_seconds: float
    stage_cache_hit_rate: float
    llm_tasks: list[TaskUsage]
    llm_calls: int
    llm_cache_hit_rate: float
    llm_input_tokens: int
    llm_output_tokens: int
    llm_cost_usd_estimate: float
    funnel: dict[str, int]
    clips: list[ClipLine]
    delivered_clips: int
    human_approved: int
    per_delivered_clip: dict[str, float]


def _stage_lines(session: Session) -> tuple[list[StageLine], float, float]:
    plan = session.pipeline.plan(["render"])
    db = session.ws.db
    owners = [session.source.source_id] + ([session.job.job_id] if session.job else [])
    marks = ",".join("?" * len(owners))
    rows = db.query(
        f"SELECT stage, fingerprint, cache_hit, duration_s, resources FROM stage_runs "
        f"WHERE owner_id IN ({marks}) AND status='ok' ORDER BY id",
        tuple(owners),
    )
    compute: dict[tuple[str, str], Any] = {}
    hits = total = 0
    for row in rows:
        total += 1
        hits += int(row["cache_hit"])
        if not row["cache_hit"]:
            compute[(row["stage"], row["fingerprint"])] = row
    lines: list[StageLine] = []
    seconds = 0.0
    for p in plan:
        run = compute.get((p.stage, p.fingerprint))
        res = json.loads(run["resources"]) if run is not None and run["resources"] else {}
        dur = float(run["duration_s"]) if run is not None else None
        seconds += dur or 0.0
        lines.append(
            StageLine(
                stage=p.stage,
                scope=p.scope,
                cached_now=p.cached,
                compute_s=dur,
                cpu_avg=res.get("cpu_percent_avg"),
                rss_mb_max=res.get("rss_mb_max"),
                gpu_util_avg=res.get("gpu_util_avg"),
                gpu_mem_mb_max=res.get("gpu_mem_mb_max"),
            )
        )
    return lines, seconds, (hits / total if total else 0.0)


def _llm_usage(session: Session) -> list[TaskUsage]:
    if session.job is None:
        return []
    rows = session.ws.db.query("SELECT * FROM llm_calls WHERE job_id=?", (session.job.job_id,))
    tasks: dict[str, TaskUsage] = defaultdict(lambda: TaskUsage(task=""))
    for r in rows:
        t = tasks[r["task"]]
        t.task = r["task"]
        if r["cache_hit"]:
            t.cache_hits += 1
            continue
        t.calls += 1
        t.attempts += int(r["attempts"])
        t.failures += int(r["status"] != "ok")
        t.prompt_chars += int(r["prompt_chars"])
        t.est_prompt_tokens += int(r["est_prompt_tokens"])
        t.input_tokens += int(r["input_tokens"] or 0)
        t.output_tokens += int(r["output_tokens"] or 0)
        t.cached_input_tokens += int(r["cached_input_tokens"] or 0)
        t.cost_usd_estimate += float(r["cost_usd"] or 0.0)
        t.seconds += float(r["duration_s"])
    return sorted(tasks.values(), key=lambda t: t.task)


def _final_edl(session: Session) -> EDL | None:
    out = cached_output(session, "render")
    if out is not None and out.path("edl_final.json").is_file():
        return out.load("edl_final.json", EDL)
    edl = cached_output(session, "edl")
    return edl.load("edl.json", EDL) if edl else None


def build_report(session: Session) -> JobReport:
    assert session.job is not None
    stages, compute_s, stage_hit = _stage_lines(session)
    tasks = _llm_usage(session)
    calls = sum(t.calls for t in tasks)
    hits = sum(t.cache_hits for t in tasks)
    rank = cached_output(session, "rank")
    funnel = rank.load("selection.json", Selection).funnel if rank else {}
    edl = _final_edl(session)
    clips: list[ClipLine] = []
    delivered = 0
    for c in edl.clips if edl else []:
        outputs = {r.aspect: r.output for r in c.renders if r.output}
        qa = {r.aspect: r.qa_passed for r in c.renders}
        if c.renders and all(r.qa_passed for r in c.renders):
            delivered += 1
        clips.append(
            ClipLine(
                clip_id=c.clip_id,
                rank=c.rank,
                status=c.status,
                title=c.title,
                start=c.start,
                end=c.end,
                final_score=c.final_score,
                decision_source=c.decision_source,
                outputs={k: v for k, v in outputs.items() if v},
                qa=qa,
                qa_issues=[i for r in c.renders for i in r.qa_issues],
            )
        )
    approved = sum(1 for c in edl.clips if c.status == "approved") if edl else 0
    in_tok = sum(t.input_tokens for t in tasks)
    out_tok = sum(t.output_tokens for t in tasks)
    per = max(1, delivered)
    return JobReport(
        job_id=session.job.job_id,
        source_path=session.source.path,
        source_duration=session.source.duration,
        backend=session.cfg.reasoning.backend,
        stages=stages,
        compute_seconds=round(compute_s, 2),
        stage_cache_hit_rate=round(stage_hit, 3),
        llm_tasks=tasks,
        llm_calls=calls,
        llm_cache_hit_rate=round(hits / (hits + calls), 3) if hits + calls else 0.0,
        llm_input_tokens=in_tok,
        llm_output_tokens=out_tok,
        llm_cost_usd_estimate=round(sum(t.cost_usd_estimate for t in tasks), 4),
        funnel=funnel,
        clips=clips,
        delivered_clips=delivered,
        human_approved=approved,
        per_delivered_clip={
            "compute_seconds": round(compute_s / per, 2),
            "llm_calls": round(calls / per, 2),
            "llm_input_tokens": round(in_tok / per, 1),
            "llm_output_tokens": round(out_tok / per, 1),
        },
    )


def print_report(console: Console, rep: JobReport) -> None:
    console.print(
        f"[bold]{rep.job_id}[/]  source {Path(rep.source_path).name} "
        f"({fmt_ts(rep.source_duration)})  backend {rep.backend}"
    )
    t = Table("stage", "scope", "cached now", "compute s", "cpu %", "rss MB", "gpu %", "vram MB")
    for s in rep.stages:
        t.add_row(
            s.stage,
            s.scope,
            "yes" if s.cached_now else "no",
            f"{s.compute_s:.1f}" if s.compute_s is not None else "-",
            f"{s.cpu_avg:.0f}" if s.cpu_avg is not None else "-",
            f"{s.rss_mb_max:.0f}" if s.rss_mb_max is not None else "-",
            f"{s.gpu_util_avg:.0f}" if s.gpu_util_avg is not None else "-",
            f"{s.gpu_mem_mb_max:.0f}" if s.gpu_mem_mb_max is not None else "-",
        )
    console.print(t)
    u = Table(
        "task",
        "calls",
        "cache hits",
        "attempts",
        "prompt chars",
        "in tok",
        "out tok",
        "est. $",
        "seconds",
    )
    for task in rep.llm_tasks:
        u.add_row(
            task.task,
            str(task.calls),
            str(task.cache_hits),
            str(task.attempts),
            str(task.prompt_chars),
            str(task.input_tokens),
            str(task.output_tokens),
            f"{task.cost_usd_estimate:.3f}",
            f"{task.seconds:.0f}",
        )
    console.print(u)
    console.print(
        f"compute {rep.compute_seconds:.0f}s | stage cache hit rate {rep.stage_cache_hit_rate:.0%}"
        f" | LLM calls {rep.llm_calls} (cache hit rate {rep.llm_cache_hit_rate:.0%})"
        f" | tokens in {rep.llm_input_tokens} out {rep.llm_output_tokens}"
        f" | API-equivalent estimate ${rep.llm_cost_usd_estimate:.3f} (subscription runs are not"
        " billed per call)"
    )
    console.print("Funnel: " + " -> ".join(f"{k} {v}" for k, v in rep.funnel.items()))
    console.print(
        f"Delivered clips (all renders passed QA): {rep.delivered_clips}; human-approved: "
        f"{rep.human_approved}; per delivered clip: {rep.per_delivered_clip}"
    )


# ---------------------------------------------------------------- HTML review page

_CSS = """
body{font-family:Segoe UI,Arial,sans-serif;margin:24px;background:#fafafa;color:#222}
h1{font-size:20px}.card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:14px;
margin:14px 0}.meta{color:#555;font-size:13px}.status{font-weight:600;padding:2px 8px;
border-radius:10px;background:#eee}.approved{background:#d6f5d6}.rejected{background:#f8d7da}
.pending{background:#fff3cd}video{max-height:420px;margin:6px 8px 6px 0;background:#000}
.kf{height:90px;margin:2px;border-radius:4px}.bar{display:inline-block;height:8px;
background:#4a7;border-radius:4px;vertical-align:middle}.scores td{padding:1px 8px;font-size:13px}
code{background:#f0f0f0;padding:2px 5px;border-radius:4px;font-size:12px}
.issue{color:#b00}.transcript{font-size:13px;color:#333;max-height:120px;overflow:auto}
table.rej td{padding:2px 8px;font-size:13px}
"""


def _rel(from_dir: Path, target: Path) -> str:
    return Path(os.path.relpath(target, from_dir)).as_posix()


def write_html_review(session: Session, rep: JobReport) -> Path:
    assert session.job is not None
    job_dir = session.ws.job_dir(session.job.job_id)
    edl = _final_edl(session)
    scenes = cached_output(session, "scenes")
    verify = cached_output(session, "verify")
    verifs = (
        {v.candidate_id: v for v in verify.load("verification.json", VerificationSet).verifications}
        if verify
        else {}
    )
    rank = cached_output(session, "rank")
    esc = html.escape
    jid = session.job.job_id
    parts = [
        f"<!doctype html><html><head><meta charset='utf-8'><title>Review {esc(jid)}</title>"
        f"<style>{_CSS}</style></head><body>",
        f"<h1>Clip review - {esc(Path(rep.source_path).name)}</h1>",
        f"<p class='meta'>job <code>{esc(jid)}</code> | duration {fmt_ts(rep.source_duration)} | "
        f"backend {esc(rep.backend)} | LLM calls {rep.llm_calls} | compute "
        f"{rep.compute_seconds:.0f}s | funnel "
        + esc(" -> ".join(f"{k} {v}" for k, v in rep.funnel.items()))
        + "</p>",
    ]
    for c in edl.clips if edl else []:
        v = verifs.get(c.evidence.candidate_id or "")
        parts.append("<div class='card'>")
        parts.append(
            f"<div><span class='status {esc(c.status)}'>{esc(c.status)}</span> "
            f"<b>#{c.rank} {esc(c.title)}</b> <code>{esc(c.clip_id)}</code></div>"
        )
        parts.append(
            f"<div class='meta'>{fmt_ts(c.start)} - {fmt_ts(c.end)} ({c.duration:.1f}s) | score "
            f"{c.final_score:.2f} | source {esc(c.decision_source)}"
            + (f" | hook: <i>{esc(c.hook_text)}</i>" if c.hook_text else "")
            + "</div>"
        )
        for r in c.renders:
            if r.output:
                src = _rel(job_dir, job_dir / r.output)
                parts.append(f"<video controls preload='metadata' src='{esc(src)}'></video>")
        if scenes is not None:
            for kf_t in c.evidence.keyframe_times[:6]:
                kf_file = next((k.path for k in _keyframes(scenes) if abs(k.t - kf_t) < 1e-3), None)
                if kf_file:
                    parts.append(
                        f"<img class='kf' src='{esc(_rel(job_dir, scenes.dir / kf_file))}' "
                        f"title='{fmt_ts(kf_t)}'>"
                    )
        if c.scores:
            parts.append("<table class='scores'>")
            for k, val in c.scores.items():
                parts.append(
                    f"<tr><td>{esc(k)}</td><td>{val:.1f}</td><td><span class='bar' "
                    f"style='width:{max(2, val * 12):.0f}px'></span></td></tr>"
                )
            parts.append("</table>")
        reasons = c.reasons or (v.reasons if v else [])
        if reasons:
            parts.append("<ul>" + "".join(f"<li>{esc(r)}</li>" for r in reasons) + "</ul>")
        if v and v.context_dependencies:
            parts.append(
                "<div class='meta'>context dependencies: "
                + esc("; ".join(v.context_dependencies))
                + "</div>"
            )
        issues = [i for r in c.renders for i in r.qa_issues]
        if issues:
            parts.append("<div class='issue'>QA: " + esc("; ".join(issues)) + "</div>")
        parts.append(f"<div class='transcript'>{esc(c.transcript)}</div>")
        parts.append(
            f"<p class='meta'><code>python -m clipper approve {esc(jid)} {esc(c.clip_id)}</code> "
            f"<code>python -m clipper reject {esc(jid)} {esc(c.clip_id)}</code> "
            f"<code>python -m clipper edit {esc(jid)} {esc(c.clip_id)} --start .. --end ..</code>"
            "</p></div>"
        )
    if rank is not None:
        selection = rank.load("selection.json", Selection)
        rejected = [c for c in selection.clips if c.status != "selected"]
        if rejected:
            parts.append("<h2>Backups and rejected candidates</h2><table class='rej'>")
            for rc in rejected:
                rv = verifs.get(rc.candidate_id)
                parts.append(
                    f"<tr><td><code>{esc(rc.clip_id)}</code></td><td>{esc(rc.status)}</td>"
                    f"<td>{rc.final_score:.2f}</td><td>{esc(', '.join(rc.rejection_codes))}</td>"
                    f"<td>{esc(rv.title if rv else '')}</td></tr>"
                )
            parts.append("</table>")
    parts.append("</body></html>")
    out = job_dir / "review.html"
    out.write_text("\n".join(parts), encoding="utf-8")
    write_model(job_dir / "report.json", rep)
    return out


def _keyframes(scenes_out: StageOutput) -> list[Keyframe]:
    return scenes_out.load("scenes.json", SceneAnalysis).keyframes
