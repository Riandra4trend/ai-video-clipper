"""Stage 3 of the funnel: deep contextual verification with progressive retrieval.

Per shortlisted candidate: build a Layer-4 context pack (pre-expanded when local flags show
a dependency), ask for a verdict + refined boundaries + criterion scores, and expand the
window only when the reasoner says context is insufficient (bounded by max_expansions).
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from clipper.context.retrieval import EvidenceIndex, build_pack, pre_expansion
from clipper.editorial.candidates import CANDIDATES_FILE
from clipper.editorial.common import (
    EVIDENCE_DEPS,
    clamp_range,
    complete_sentence_span,
    load_index,
)
from clipper.editorial.discovery import DISCOVERY_FILE
from clipper.editorial.llm_models import VerifyAnswer
from clipper.editorial.prompts import (
    PROMPT_VERSION,
    SYSTEM_EDITOR,
    VERIFY,
    language_name,
    profile_brief,
)
from clipper.errors import BudgetExceededError
from clipper.pipeline.stage import RunContext, Stage, StageOutput
from clipper.reasoning.engine import ReasoningEngine
from clipper.schemas.candidates import (
    BrollRef,
    Candidate,
    CandidateSet,
    CriterionScores,
    DiscoveryResult,
    RejectionCode,
    Verification,
    VerificationSet,
)
from clipper.schemas.context import Sentence
from clipper.storage.io import write_model

log = logging.getLogger(__name__)
VERIFY_FILE = "verification.json"


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(x)))


def validate_answer(answer: VerifyAnswer, lo: int, hi: int) -> list[str]:
    errors = []
    if not (lo <= answer.start_sentence <= answer.end_sentence < hi):
        errors.append(
            f"start_sentence/end_sentence must satisfy {lo} <= start <= end <= {hi - 1} "
            f"(sentences shown); got {answer.start_sentence}-{answer.end_sentence}"
        )
    if answer.verdict == "reject" and not answer.rejection_codes:
        errors.append("a rejected clip needs at least one rejection code")
    if not answer.title.strip() and answer.verdict == "approve":
        errors.append("approved clips need a title")
    return errors


def repair_span(sents: Sequence[Sentence], s0: int, s1: int) -> tuple[int, int, list[str]]:
    """Deterministic boundary repair: never start/end inside an unfinished utterance."""
    r0, r1 = complete_sentence_span(sents, s0, s1)
    notes = []
    if r0 != s0:
        notes.append(f"start extended {s0}->{r0} to include the beginning of the sentence")
    if r1 != s1:
        notes.append(f"end extended {s1 - 1}->{r1 - 1} to finish the sentence")
    return r0, r1, notes


def llm_verify(
    engine: ReasoningEngine,
    index: EvidenceIndex,
    ctx: RunContext,
    cand: Candidate,
    core: tuple[int, int],
) -> Verification:
    cfg = ctx.cfg.discovery
    profile = ctx.cfg.profile
    step = max(1, cfg.expansion_step)
    flags = index.dependency_flags(*core)
    extra_before, extra_after = pre_expansion(flags, step)
    before = cfg.context_before + extra_before
    after = cfg.context_after + extra_after
    language = language_name(profile.output_language or index.structure.language)
    brief = profile_brief(profile)
    keys: list[str] = []
    level = 0
    while True:
        pack = build_pack(index, cand.id, core, before=before, after=after, level=level)
        lo, hi = pack.before_sentences[0], pack.after_sentences[1]
        duration = index.sentences[core[1] - 1].end - index.sentences[core[0]].start
        prompt = VERIFY.format(
            brief=brief,
            language=language,
            max_more=step * 2,
            candidate_id=cand.id,
            duration=duration,
            flags=", ".join(pack.dependency_flags) or "none",
            pack=pack.text,
        )
        result = engine.call(
            "verify",
            SYSTEM_EDITOR,
            prompt,
            VerifyAnswer,
            validate=functools.partial(validate_answer, lo=lo, hi=hi),
        )
        keys.append(result.key)
        answer = result.value
        if answer.verdict == "need_more_context" and level < cfg.max_expansions:
            more_b = int(_clamp(answer.more_context.before, 0, step * 2))
            more_a = int(_clamp(answer.more_context.after, 0, step * 2))
            if more_b == 0 and more_a == 0:
                more_b = more_a = step
            before += more_b
            after += more_a
            level += 1
            log.info(
                "verify %s: expanding context (+%d/+%d) level %d", cand.id, more_b, more_a, level
            )
            continue
        break
    sents = index.sentences
    s0, s1 = clamp_range(answer.start_sentence, answer.end_sentence, lo, hi)
    s0, s1, repair_notes = repair_span(sents, s0, s1)
    codes: list[RejectionCode] = list(dict.fromkeys(answer.rejection_codes))
    verdict = answer.verdict
    if verdict == "need_more_context":
        verdict = "reject"
        codes = [*codes, "missing_context"] if "missing_context" not in codes else codes
    sc = answer.scores
    return Verification(
        candidate_id=cand.id,
        verdict=verdict,
        scores=CriterionScores(
            hook=_clamp(sc.hook, 0, 10),
            standalone=_clamp(sc.standalone, 0, 10),
            storytelling=_clamp(sc.storytelling, 0, 10),
            clarity=_clamp(sc.clarity, 0, 10),
            audience=_clamp(sc.audience, 0, 10),
            visual=_clamp(sc.visual, 0, 10),
            novelty=_clamp(sc.novelty, 0, 10),
        ),
        sentence_start=s0,
        sentence_end=s1,
        start=sents[s0].start,
        end=sents[s1 - 1].end,
        title=answer.title.strip()[:100],
        hook_text=answer.hook_text.strip()[:120],
        description=answer.description.strip(),
        reasons=[r.strip() for r in answer.reasons if r.strip()][:6],
        rejection_codes=codes if verdict == "reject" else [],
        context_dependencies=answer.context_dependencies,
        misrepresentation_risk=_clamp(answer.misrepresentation_risk, 0, 1),
        confidence=_clamp(answer.confidence, 0, 1),
        expansions=level,
        editing_notes=[*repair_notes, *answer.editing_notes],
        broll=[
            BrollRef(
                sentence_start=max(s0, min(b.start_sentence, s1 - 1)),
                sentence_end=max(s0, min(b.end_sentence, s1 - 1)) + 1,
                query=b.query,
                reason=b.reason,
            )
            for b in answer.broll
        ],
        hashtags=[h.lstrip("#") for h in answer.hashtags][:8],
        decision_source="llm",
        context_chars=pack.chars,
        llm_keys=keys,
    )


def heuristic_verify(index: EvidenceIndex, cand: Candidate, core: tuple[int, int]) -> Verification:
    f = cand.features
    sents = index.sentences
    s0, s1, repair_notes = repair_span(sents, *core)
    words = sum(s.word_end - s.word_start for s in sents[s0:s1]) or 1
    low = sum(s.low_conf_words for s in sents[s0:s1]) / words
    scores = CriterionScores(
        hook=round(10 * f.hook, 2),
        standalone=round(10 * f.completeness * (1 - 0.6 * f.dependency_risk), 2),
        storytelling=round(10 * max(0.8 * f.qa_structure, f.semantic_hint, 0.4 * f.coherence), 2),
        clarity=round(10 * (0.5 * f.speech_density + 0.5 * f.coherence) * (1 - low), 2),
        audience=round(10 * (0.5 * f.topic_priority + 0.5 * f.semantic_hint), 2),
        visual=round(10 * max(f.face_presence, 0.6 * f.screen_content), 2),
        novelty=5.0,
    )
    codes: list[RejectionCode] = []
    if "avoid_topic" in cand.flags:
        codes.append("avoid_topic")
    if f.completeness < 0.4:
        codes.append("incomplete_explanation")
    if f.dependency_risk > 0.6:
        codes.append("missing_context")
    first = sents[s0].text
    title = first if len(first) <= 70 else first[:69].rstrip() + "…"
    return Verification(
        candidate_id=cand.id,
        verdict="reject" if codes else "approve",
        scores=scores,
        sentence_start=s0,
        sentence_end=s1,
        start=sents[s0].start,
        end=sents[s1 - 1].end,
        title=title,
        hook_text=first if len(first.split()) <= 12 else "",
        description="",
        reasons=[f"heuristic features: score {cand.heuristic_score:.3f}"],
        editing_notes=repair_notes,
        rejection_codes=codes,
        context_dependencies=[fl for fl in cand.flags if fl.startswith("depends_on:")],
        misrepresentation_risk=0.0,
        confidence=0.35,
        decision_source="heuristic",
    )


class VerifyStage(Stage):
    name = "verify"
    version = "3"
    scope = "job"
    deps = ("discovery", "candidates", *EVIDENCE_DEPS)
    description = "deep contextual verification"

    def config_slice(self, ctx: RunContext) -> Any:
        d = ctx.cfg.discovery
        return {
            "verify_count": d.verify_count,
            "context_before": d.context_before,
            "context_after": d.context_after,
            "max_expansions": d.max_expansions,
            "expansion_step": d.expansion_step,
            "reasoner": ctx.engine.identity("verify"),
            "prompt_version": PROMPT_VERSION,
            "profile": ctx.cfg.profile,
        }

    def run(
        self, ctx: RunContext, inputs: Mapping[str, StageOutput], out_dir: Path
    ) -> dict[str, Any]:
        cands = {
            c.id: c for c in inputs["candidates"].load(CANDIDATES_FILE, CandidateSet).candidates
        }
        disc = inputs["discovery"].load(DISCOVERY_FILE, DiscoveryResult)
        decisions = {d.candidate_id: d for d in disc.decisions}
        targets = disc.shortlisted[: ctx.cfg.discovery.verify_count]
        index = load_index(ctx, inputs)
        engine = ctx.engine

        def work(cid: str) -> Verification | None:
            d = decisions[cid]
            core = (d.sentence_start, d.sentence_end)
            if not engine.is_llm:
                return heuristic_verify(index, cands[cid], core)
            try:
                return llm_verify(engine, index, ctx, cands[cid], core)
            except BudgetExceededError as exc:
                log.warning("verify %s skipped: %s", cid, exc)
                return None

        results = engine.map(work, targets)
        verifications = [v for v in results if v is not None]
        unverified = [cid for cid, v in zip(targets, results, strict=True) if v is None]
        write_model(
            out_dir / VERIFY_FILE,
            VerificationSet(verifications=verifications, unverified=unverified),
        )
        return {
            "verified": len(verifications),
            "approved": sum(1 for v in verifications if v.verdict == "approve"),
            "unverified": len(unverified),
            "expansions": sum(v.expansions for v in verifications),
            "context_chars": sum(v.context_chars for v in verifications),
        }
