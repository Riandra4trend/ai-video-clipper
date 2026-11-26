"""Stage 4 of the funnel: final ranking.

Deterministic: blends LLM criterion scores with local measurements, applies configurable
weights, hard rejection rules and duplicate suppression, then selects ``final_count`` clips.
Changing weights re-runs only this stage (LLM verdicts are reused from cache/artifacts).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from clipper.config import ScoringConfig
from clipper.context.text import TfIdf, content_tokens, cosine, starts_with_connector
from clipper.editorial.candidates import CANDIDATES_FILE
from clipper.editorial.common import ends_inside_utterance, starts_inside_utterance
from clipper.editorial.discovery import DISCOVERY_FILE
from clipper.editorial.verify import VERIFY_FILE
from clipper.pipeline.stage import RunContext, Stage, StageOutput
from clipper.schemas.candidates import (
    CRITERIA,
    Candidate,
    CandidateSet,
    CriterionScores,
    DiscoveryResult,
    RankedClip,
    RejectionCode,
    Selection,
    Verification,
    VerificationSet,
)
from clipper.schemas.common import shared_ratio
from clipper.schemas.context import ClipDuration, Sentence, StructuredContext
from clipper.storage.io import write_model

SELECTION_FILE = "selection.json"


def local_completeness(sents: Sequence[Sentence], s0: int, s1: int) -> float:
    first, last = sents[s0], sents[s1 - 1]
    start = 1.0 - 0.5 * float(starts_with_connector(first.text))
    if starts_inside_utterance(sents, s0):
        start -= 0.5
    nxt_gap = sents[s1].start - last.end if s1 < len(sents) else 1.0
    end = 0.6 * float(last.terminal) + 0.4 * float(nxt_gap >= 0.4 or s1 >= len(sents))
    return 0.5 * max(0.0, start) + 0.5 * end


def blended_scores(
    v: Verification, cand: Candidate, sents: Sequence[Sentence], llm_weight: float
) -> CriterionScores:
    f = cand.features
    if v.decision_source != "llm":
        return v.scores
    w = llm_weight
    visual_local = 10 * max(f.face_presence, 0.6 * f.screen_content)
    standalone_local = 10 * local_completeness(sents, v.sentence_start, v.sentence_end)
    return v.scores.model_copy(
        update={
            "visual": round(w * v.scores.visual + (1 - w) * visual_local, 3),
            "standalone": round(w * v.scores.standalone + (1 - w) * standalone_local, 3),
        }
    )


def hard_rejections(
    v: Verification,
    cand: Candidate,
    scores: CriterionScores,
    sents: Sequence[Sentence],
    scoring: ScoringConfig,
    duration_bounds: ClipDuration,
) -> list[RejectionCode]:
    d = duration_bounds
    codes: list[RejectionCode] = list(v.rejection_codes) if v.verdict == "reject" else []
    if v.misrepresentation_risk > scoring.max_misrepresentation_risk:
        codes.append("misrepresentation")
    if scores.standalone < scoring.min_standalone:
        codes.append("missing_context")
    duration = v.end - v.start
    if duration < d.min * 0.85:
        codes.append("too_short")
    if duration > d.max * 1.15:
        codes.append("too_long")
    if "avoid_topic" in cand.flags:
        codes.append("avoid_topic")
    # verify already extended boundaries across split utterances; what remains is unrepairable
    if ends_inside_utterance(sents, v.sentence_end):
        codes.append("cut_off_ending")
    if starts_inside_utterance(sents, v.sentence_start):
        codes.append("cut_off_start")
    return list(dict.fromkeys(codes))


def rank_clips(
    verifications: Sequence[Verification],
    unverified: Sequence[str],
    cands: Mapping[str, Candidate],
    sents: Sequence[Sentence],
    scoring: ScoringConfig,
    duration_bounds: ClipDuration,
    final_count: int | None,
    replay_weight: float = 0.0,
) -> list[RankedClip]:
    """Selected clips (by score), then backups, then rejected - ranks assigned in that order."""
    weights = {k: scoring.weights.get(k, 0.0) for k in CRITERIA}
    docs = {
        v.candidate_id: content_tokens(
            " ".join(s.text for s in sents[v.sentence_start : v.sentence_end])
        )
        for v in verifications
    }
    tfidf = TfIdf(list(docs.values()))
    vecs = {cid: tfidf.vector(toks) for cid, toks in docs.items()}

    prelim: list[tuple[float, Verification, CriterionScores, list[RejectionCode]]] = []
    for v in verifications:
        cand = cands[v.candidate_id]
        scores = blended_scores(v, cand, sents, scoring.llm_weight)
        codes = hard_rejections(v, cand, scores, sents, scoring, duration_bounds)
        prelim.append((scores.weighted(weights), v, scores, codes))

    def priority(item: tuple[float, Verification, CriterionScores, list[RejectionCode]]) -> float:
        score, verif, _, _ = item
        interest = cands[verif.candidate_id].features.replay_interest
        return score + replay_weight * 10 * interest

    prelim.sort(key=lambda x: (-priority(x), x[1].start))

    selected: list[Verification] = []
    ranked: list[RankedClip] = []
    backups: list[RankedClip] = []
    rejected: list[RankedClip] = []
    for _, v, scores, codes in prelim:
        notes: list[str] = []
        if replay_weight and cands[v.candidate_id].features.replay_interest:
            interest = cands[v.candidate_id].features.replay_interest
            notes.append(f"YouTube replay intensity: {interest:.0%} (relative)")
        max_sim = 0.0
        if not codes:
            for other in selected:
                sim = cosine(vecs[v.candidate_id], vecs[other.candidate_id])
                shared = shared_ratio(v.start, v.end, other.start, other.end)
                max_sim = max(max_sim, sim)
                if shared > scoring.dedup_overlap or sim > scoring.dedup_text_similarity:
                    codes = [*codes, "duplicate"]
                    notes.append(
                        f"duplicates {other.candidate_id} ({shared:.0%} of the shorter clip "
                        f"shared, text similarity {sim:.2f})"
                    )
                    break
        novelty_local = 10 * (1 - max_sim)
        if v.decision_source == "llm":
            novelty = scoring.llm_weight * scores.novelty + (1 - scoring.llm_weight) * novelty_local
        else:
            novelty = novelty_local
        scores = scores.model_copy(update={"novelty": round(novelty, 3)})
        final = round(scores.weighted(weights), 3)
        if not codes and final < scoring.min_final_score:
            codes = ["low_score"]
        entry = RankedClip(
            clip_id=v.candidate_id,
            candidate_id=v.candidate_id,
            rank=0,
            final_score=final,
            breakdown={k: float(getattr(scores, k)) for k in CRITERIA},
            status="rejected" if codes else "selected",
            rejection_codes=list(dict.fromkeys(codes)),
            notes=notes,
        )
        if codes:
            rejected.append(entry)
        elif final_count is None or len(selected) < final_count:
            selected.append(v)
            ranked.append(entry)
        else:
            backups.append(entry.model_copy(update={"status": "backup"}))
    for cid in unverified:
        rejected.append(
            RankedClip(
                clip_id=cid,
                candidate_id=cid,
                rank=0,
                final_score=0.0,
                breakdown={},
                status="rejected",
                rejection_codes=["not_verified"],
                notes=["skipped: reasoning budget exhausted"],
            )
        )
    return [
        c.model_copy(update={"rank": i})
        for i, c in enumerate([*ranked, *backups, *rejected], start=1)
    ]


class RankStage(Stage):
    name = "rank"
    version = "5"
    scope = "job"
    deps = ("verify", "candidates", "discovery", "structure")
    description = "weighted ranking, hard rejections, dedup"

    def config_slice(self, ctx: RunContext) -> Any:
        return {
            "scoring": ctx.cfg.scoring,
            "final_count": ctx.cfg.discovery.final_count,
            "selection_mode": ctx.cfg.discovery.selection_mode,
            "clip_duration": ctx.cfg.profile.clip_duration,
        }

    def run(
        self, ctx: RunContext, inputs: Mapping[str, StageOutput], out_dir: Path
    ) -> dict[str, Any]:
        scoring = ctx.cfg.scoring
        cand_set = inputs["candidates"].load(CANDIDATES_FILE, CandidateSet)
        vset = inputs["verify"].load(VERIFY_FILE, VerificationSet)
        disc = inputs["discovery"].load(DISCOVERY_FILE, DiscoveryResult)
        sents = inputs["structure"].load("structure.json", StructuredContext).sentences
        ordered = rank_clips(
            vset.verifications,
            vset.unverified,
            {c.id: c for c in cand_set.candidates},
            sents,
            scoring,
            ctx.cfg.profile.clip_duration,
            ctx.cfg.discovery.final_count,
            {"ai": 0.0, "mixed": 0.2, "replay": 0.5}[ctx.cfg.discovery.selection_mode],
        )
        funnel = {
            "windows": cand_set.windows_considered,
            "prefilter": len(cand_set.candidates),
            "discovery_kept": sum(1 for d in disc.decisions if d.keep),
            "shortlisted": len(disc.shortlisted),
            "verified": len(vset.verifications),
            "approved_by_verifier": sum(1 for v in vset.verifications if v.verdict == "approve"),
            "selected": sum(1 for c in ordered if c.status == "selected"),
            "backup": sum(1 for c in ordered if c.status == "backup"),
        }
        weights = {k: scoring.weights.get(k, 0.0) for k in CRITERIA}
        write_model(
            out_dir / SELECTION_FILE, Selection(weights=weights, clips=ordered, funnel=funnel)
        )
        return funnel
