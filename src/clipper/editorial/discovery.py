"""Stage 2 of the funnel: AI discovery - cheap batched triage of prefiltered candidates.

Each call sees ~8 candidates with minimal context (their transcript plus one neighbouring
sentence each side, local flags and the global summary) and returns keep/priority/boundary
suggestions. Heuristic mode keeps the best local scores.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from clipper.context.formatting import render_sentences
from clipper.context.retrieval import EvidenceIndex
from clipper.editorial.candidates import CANDIDATES_FILE
from clipper.editorial.common import EVIDENCE_DEPS, clamp_range, load_index
from clipper.editorial.llm_models import DiscoveryAnswer
from clipper.editorial.prompts import DISCOVERY, PROMPT_VERSION, SYSTEM_EDITOR, profile_brief
from clipper.pipeline.stage import RunContext, Stage, StageOutput
from clipper.schemas.candidates import Candidate, CandidateSet, DiscoveryDecision, DiscoveryResult
from clipper.schemas.common import fmt_ts
from clipper.storage.io import write_model

DISCOVERY_FILE = "discovery.json"
MAX_SHIFT = 3


def render_candidate(index: EvidenceIndex, c: Candidate) -> str:
    sents = index.sentences
    parts = [
        f"=== {c.id} | {fmt_ts(c.start)}-{fmt_ts(c.end)} ({c.duration:.0f} s) | "
        f"origin: {', '.join(c.origin)} | flags: {', '.join(c.flags) or 'none'}"
    ]
    if c.features.replay_interest:
        parts.append(f"YouTube replay intensity: {c.features.replay_interest:.2f} (relative, 0-1)")
    if c.sentence_start > 0:
        prev = sents[c.sentence_start - 1]
        parts.append(f"before: [{prev.i}] {prev.text[:200]}")
    parts.append(
        render_sentences(
            sents,
            c.sentence_start,
            c.sentence_end,
            paragraph_starts=index.par_starts,
            names=index.names,
        )
    )
    if c.sentence_end < len(sents):
        nxt = sents[c.sentence_end]
        parts.append(f"after: [{nxt.i}] {nxt.text[:200]}")
    return "\n".join(parts)


def validate_batch(answer: DiscoveryAnswer, batch: Sequence[Candidate], n_sents: int) -> list[str]:
    errors: list[str] = []
    expected = {c.id: c for c in batch}
    got = [d.candidate_id for d in answer.decisions]
    missing = set(expected) - set(got)
    extra = set(got) - set(expected)
    if missing:
        errors.append(f"missing decisions for: {sorted(missing)}")
    if extra:
        errors.append(f"unknown candidate ids: {sorted(extra)}")
    if len(got) != len(set(got)):
        errors.append("duplicate candidate ids")
    for d in answer.decisions:
        c = expected.get(d.candidate_id)
        if c is None:
            continue
        if d.start_sentence > d.end_sentence:
            errors.append(f"{d.candidate_id}: start_sentence after end_sentence")
        if (
            abs(d.start_sentence - c.sentence_start) > MAX_SHIFT
            or abs(d.end_sentence - (c.sentence_end - 1)) > MAX_SHIFT
        ):
            errors.append(
                f"{d.candidate_id}: boundaries may move at most {MAX_SHIFT} sentences from "
                f"[{c.sentence_start}]-[{c.sentence_end - 1}]"
            )
        if not (0 <= d.start_sentence < n_sents and 0 <= d.end_sentence < n_sents):
            errors.append(f"{d.candidate_id}: sentence id out of range")
    return errors


def heuristic_discovery(cands: Sequence[Candidate], count: int) -> list[DiscoveryDecision]:
    ranked = sorted(cands, key=lambda c: -c.heuristic_score)
    top = {c.id for c in ranked[:count] if "avoid_topic" not in c.flags}
    hi = max((c.heuristic_score for c in cands), default=1.0) or 1.0
    lo = min((c.heuristic_score for c in cands), default=0.0)
    out = []
    for c in cands:
        norm = (c.heuristic_score - lo) / max(1e-6, hi - lo)
        out.append(
            DiscoveryDecision(
                candidate_id=c.id,
                keep=c.id in top,
                priority=round(10 * norm, 2),
                reason=f"heuristic score {c.heuristic_score:.3f}"
                + (f"; flags: {', '.join(c.flags)}" if c.flags else ""),
                sentence_start=c.sentence_start,
                sentence_end=c.sentence_end,
            )
        )
    return out


class DiscoveryStage(Stage):
    name = "discovery"
    version = "2"
    scope = "job"
    deps = ("candidates", *EVIDENCE_DEPS)
    description = "AI discovery: batched triage"

    def config_slice(self, ctx: RunContext) -> Any:
        d = ctx.cfg.discovery
        return {
            "discovery_count": d.discovery_count,
            "batch_size": d.batch_size,
            "reasoner": ctx.engine.identity("discovery"),
            "prompt_version": PROMPT_VERSION,
            "profile": ctx.cfg.profile,
        }

    def run(
        self, ctx: RunContext, inputs: Mapping[str, StageOutput], out_dir: Path
    ) -> dict[str, Any]:
        cands = inputs["candidates"].load(CANDIDATES_FILE, CandidateSet).candidates
        count = ctx.cfg.discovery.discovery_count
        engine = ctx.engine
        if not engine.is_llm:
            decisions = heuristic_discovery(cands, count)
            source = "heuristic"
        else:
            index = load_index(ctx, inputs)
            n = len(index.sentences)
            brief = profile_brief(ctx.cfg.profile)
            size = max(1, ctx.cfg.discovery.batch_size)
            batches = [cands[i : i + size] for i in range(0, len(cands), size)]

            def run_batch(batch: list[Candidate]) -> list[DiscoveryDecision]:
                prompt = DISCOVERY.format(
                    brief=brief,
                    summary=index.global_ctx.summary,
                    max_shift=MAX_SHIFT,
                    candidates="\n\n".join(render_candidate(index, c) for c in batch),
                )
                answer = engine.call(
                    "discovery",
                    SYSTEM_EDITOR,
                    prompt,
                    DiscoveryAnswer,
                    validate=lambda a: validate_batch(a, batch, n),
                ).value
                out = []
                for d in answer.decisions:
                    s0, s1 = clamp_range(d.start_sentence, d.end_sentence, 0, n)
                    out.append(
                        DiscoveryDecision(
                            candidate_id=d.candidate_id,
                            keep=d.keep,
                            priority=round(max(0.0, min(10.0, d.priority)), 2),
                            reason=d.reason.strip(),
                            sentence_start=s0,
                            sentence_end=s1,
                        )
                    )
                return out

            decisions = [d for batch in engine.map(run_batch, batches) for d in batch]
            source = "llm"
        heuristic = {c.id: c.heuristic_score for c in cands}
        kept = sorted(
            (d for d in decisions if d.keep),
            key=lambda d: (-d.priority, -heuristic.get(d.candidate_id, 0.0)),
        )
        shortlisted = [d.candidate_id for d in kept[:count]]
        write_model(
            out_dir / DISCOVERY_FILE,
            DiscoveryResult(decisions=decisions, shortlisted=shortlisted, decision_source=source),
        )
        return {
            "decision_source": source,
            "candidates": len(cands),
            "kept": len(kept),
            "shortlisted": len(shortlisted),
        }
