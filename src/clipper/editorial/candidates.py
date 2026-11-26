"""Stage 1 of the funnel: deterministic local prefilter (no LLM).

Every sentence-aligned window within the profile's duration bounds is scored from local
evidence; windows seeded from the Layer-2 semantic map (highlights, important narrative
units) compete in the same pool. Non-maximum suppression with per-topic diversity keeps
``discovery.prefilter_count`` candidates.
"""

from __future__ import annotations

import bisect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from clipper.context.retrieval import EvidenceIndex
from clipper.context.text import content_tokens, hook_cue_score
from clipper.editorial.common import EVIDENCE_DEPS, load_index, profile_slice
from clipper.media.replay import clean_heatmap, replay_interest
from clipper.pipeline.stage import RunContext, Stage, StageOutput
from clipper.schemas.candidates import Candidate, CandidateFeatures, CandidateSet
from clipper.schemas.common import iou
from clipper.schemas.context import EditorialProfile
from clipper.storage.io import write_model

CANDIDATES_FILE = "candidates.json"
FUN_LABELS = {"laughter", "applause", "cheering"}

SCORE_WEIGHTS = {
    "semantic_hint": 0.24,
    "hook": 0.14,
    "completeness": 0.14,
    "coherence": 0.08,
    "qa_structure": 0.07,
    "energy": 0.05,
    "audio_events": 0.06,
    "speech_density": 0.05,
    "duration_fit": 0.07,
    "face_presence": 0.03,
    "topic_priority": 0.07,
}
DEPENDENCY_PENALTY = 0.15
AVOID_PENALTY = 0.5
FLAG_RISK = {
    "starts_with_connector": 0.3,
    "leading_reference": 0.2,
    "answers_previous_question": 0.4,
    "starts_mid_sentence": 0.5,
    "story_continues_after": 0.3,
    "ends_with_question": 0.3,
    "no_terminal_punctuation": 0.3,
    "continues_after": 0.3,
    "ends_inside_question": 0.3,
}


@dataclass
class SentenceFeatures:
    dur: np.ndarray
    words: np.ndarray
    emphasis: np.ndarray
    fun: np.ndarray
    rms: np.ndarray
    face: np.ndarray
    screen: np.ndarray
    gap_after: np.ndarray


def _prefix(values: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(values, dtype=float)])


def sentence_features(index: EvidenceIndex) -> SentenceFeatures:
    sents = index.sentences
    audio = index.audio
    hop = audio.hop_s
    rms = np.asarray(audio.rms_db, dtype=float) if audio.rms_db else np.zeros(1)
    n = len(sents)
    feats = SentenceFeatures(
        dur=np.zeros(n),
        words=np.zeros(n),
        emphasis=np.zeros(n),
        fun=np.zeros(n),
        rms=np.zeros(n),
        face=np.zeros(n),
        screen=np.zeros(n),
        gap_after=np.zeros(n),
    )
    ev_sorted = sorted(audio.events, key=lambda e: e.start)
    ev_starts = [e.start for e in ev_sorted]
    for i, s in enumerate(sents):
        feats.dur[i] = max(0.05, s.end - s.start)
        feats.words[i] = s.word_end - s.word_start
        a = int(s.start / hop) if hop > 0 else 0
        b = max(a + 1, int(np.ceil(s.end / hop))) if hop > 0 else 1
        seg = rms[min(a, len(rms) - 1) : min(b, len(rms))]
        feats.rms[i] = float(seg.mean()) if seg.size else -60.0
        lo = max(0, bisect.bisect_left(ev_starts, s.start - 30))
        for e in ev_sorted[lo:]:
            if e.start >= s.end:
                break
            if e.end <= s.start:
                continue
            if e.label == "emphasis":
                feats.emphasis[i] += 1
            elif e.label in FUN_LABELS:
                feats.fun[i] += e.score
        feats.face[i] = index.face_presence(s.start, s.end)
        feats.screen[i] = index.screen_share(s.start, s.end)
        feats.gap_after[i] = sents[i + 1].start - s.end if i + 1 < n else 0.0
    return feats


class WindowScorer:
    def __init__(self, index: EvidenceIndex, profile: EditorialProfile) -> None:
        self.index = index
        self.profile = profile
        self.sents = index.sentences
        self.f = sentence_features(index)
        self.p_dur = _prefix(self.f.dur)
        self.p_words = _prefix(self.f.words)
        self.p_emph = _prefix(self.f.emphasis)
        self.p_fun = _prefix(self.f.fun)
        self.p_rms = _prefix(self.f.rms * self.f.dur)
        self.p_face = _prefix(self.f.face * self.f.dur)
        self.p_screen = _prefix(self.f.screen * self.f.dur)
        self.p_longgap = _prefix((self.f.gap_after > 1.5).astype(float))
        valid = self.f.rms[self.f.rms > -59]
        self.rms_lo, self.rms_hi = (
            (float(np.percentile(valid, 10)), float(np.percentile(valid, 90)))
            if valid.size
            else (-40.0, -20.0)
        )
        self.topic_bounds = [t.sentence_start for t in index.structure.topics]
        self.prior_terms = [set(content_tokens(p)) for p in profile.topics_prioritize]
        self.avoid_terms = [set(content_tokens(p)) for p in profile.topics_avoid]
        self.emphasis_starts = sorted(e.start for e in index.audio.events if e.label == "emphasis")

    def _window_terms(self, s0: int, s1: int) -> set[str]:
        return {t for s in self.sents[s0:s1] for t in content_tokens(s.text)}

    @staticmethod
    def _matches(phrases: Sequence[set[str]], terms: set[str]) -> float:
        best = 0.0
        for phrase in phrases:
            if phrase:
                best = max(best, len(phrase & terms) / len(phrase))
        return best

    def features(self, s0: int, s1: int) -> tuple[CandidateFeatures, list[str]]:
        sents = self.sents
        first, last = sents[s0], sents[s1 - 1]
        dur = last.end - first.start
        flags = self.index.dependency_flags(s0, s1)
        d = self.profile.clip_duration
        span = max(1.0, (d.max - d.min) / 2)
        duration_fit = max(0.0, 1.0 - abs(dur - d.target) / span)

        opening = (
            first.text
            if first.end - first.start > 2.5 or s0 + 1 >= s1
            else (first.text + " " + sents[s0 + 1].text)
        )
        emph_open = bisect.bisect_left(
            self.emphasis_starts, first.start + 3.0
        ) - bisect.bisect_left(self.emphasis_starts, first.start)
        hook = min(1.0, 0.75 * hook_cue_score(opening) + 0.25 * min(1.0, emph_open))

        start_part = 1.0
        if "starts_with_connector" in flags:
            start_part -= 0.5
        if "leading_reference" in flags:
            start_part -= 0.3
        if "answers_previous_question" in flags:
            start_part -= 0.5
        if "starts_mid_sentence" in flags:
            start_part -= 0.6
        pause_after = self.f.gap_after[s1 - 1] if s1 < len(sents) else 1.0
        speaker_change_after = s1 < len(sents) and sents[s1].speaker != last.speaker
        end_part = (
            0.5 * float(last.terminal)
            + 0.3 * float(pause_after >= 0.5 or speaker_change_after)
            + 0.2 * float("ends_with_question" not in flags)
        )
        completeness = max(0.0, 0.5 * max(0.0, start_part) + 0.5 * end_part)

        crossings = sum(1 for b in self.topic_bounds if s0 < b < s1)
        coherence = 1.0 if crossings == 0 else 0.6 if crossings == 1 else 0.2

        qa = 0.0
        for i in range(s0, s1 - 2):
            q = sents[i]
            if q.is_question and q.speaker is not None:
                answer = [s for s in sents[i + 1 : s1] if s.speaker not in (None, q.speaker)]
                if len(answer) >= 2:
                    qa = 1.0
                    break

        total_dur = self.p_dur[s1] - self.p_dur[s0]
        mean_rms = (self.p_rms[s1] - self.p_rms[s0]) / total_dur
        energy = float(
            np.clip((mean_rms - self.rms_lo) / max(1e-6, self.rms_hi - self.rms_lo), 0, 1)
        )
        fun = self.p_fun[s1] - self.p_fun[s0]
        emph = self.p_emph[s1] - self.p_emph[s0]
        audio_events = float(min(1.0, max(fun, 0.5 * min(1.0, emph / 3.0))))
        wps = (self.p_words[s1] - self.p_words[s0]) / max(1.0, dur)
        density = 1.0 if 2.0 <= wps <= 3.6 else max(0.0, 1.0 - min(abs(wps - 2.0), abs(wps - 3.6)))
        density = max(0.0, density - 0.2 * (self.p_longgap[s1 - 1] - self.p_longgap[s0]))
        face = (self.p_face[s1] - self.p_face[s0]) / total_dur
        screen = (self.p_screen[s1] - self.p_screen[s0]) / total_dur

        hint = 0.0
        for h in self.index.global_ctx.highlights:
            inter = min(s1, h.sentence_end) - max(s0, h.sentence_start)
            if inter > 0:
                union = max(s1, h.sentence_end) - min(s0, h.sentence_start)
                hint = max(hint, h.strength * inter / union)
        for u in self.index.units_overlapping(s0, s1):
            length = u.sentence_end - u.sentence_start
            covered = min(s1, u.sentence_end) - max(s0, u.sentence_start)
            if length > 0 and covered / length >= 0.9:
                hint = max(hint, 0.8 * u.importance)

        terms = self._window_terms(s0, s1)
        topic_priority = self._matches(self.prior_terms, terms) if self.prior_terms else 0.5
        if self.avoid_terms and self._matches(self.avoid_terms, terms) >= 0.6:
            flags.append("avoid_topic")
        risk = 0.0
        for flag in flags:
            risk += FLAG_RISK.get(flag, 0.3 if flag.startswith("depends_on:") else 0.0)
        return (
            CandidateFeatures(
                hook=round(hook, 4),
                completeness=round(completeness, 4),
                coherence=coherence,
                qa_structure=qa,
                energy=round(energy, 4),
                audio_events=round(audio_events, 4),
                speech_density=round(density, 4),
                face_presence=round(float(face), 4),
                screen_content=round(float(screen), 4),
                semantic_hint=round(hint, 4),
                topic_priority=round(topic_priority, 4),
                duration_fit=round(duration_fit, 4),
                dependency_risk=round(min(1.0, risk), 4),
            ),
            flags,
        )

    @staticmethod
    def score(f: CandidateFeatures, flags: Sequence[str]) -> float:
        total: float = sum(float(getattr(f, k)) * w for k, w in SCORE_WEIGHTS.items())
        total -= DEPENDENCY_PENALTY * f.dependency_risk
        if "avoid_topic" in flags:
            total -= AVOID_PENALTY
        return round(total, 5)


def generate_windows(index: EvidenceIndex, profile: EditorialProfile) -> list[tuple[int, int]]:
    sents = index.sentences
    d = profile.clip_duration
    windows = []
    for s0 in range(len(sents)):
        for s1 in range(s0 + 1, len(sents) + 1):
            dur = sents[s1 - 1].end - sents[s0].start
            if dur > d.max:
                break
            if dur >= d.min:
                windows.append((s0, s1))
    return windows


def seed_windows(index: EvidenceIndex, profile: EditorialProfile) -> list[tuple[int, int, str]]:
    """Windows proposed by the semantic map, fitted to the duration bounds."""
    sents = index.sentences
    d = profile.clip_duration
    seeds: list[tuple[int, int, str]] = []
    spans = [
        (h.sentence_start, h.sentence_end, "semantic_highlight")
        for h in index.global_ctx.highlights
    ]
    spans += [
        (u.sentence_start, u.sentence_end, "narrative_unit")
        for u in index.global_ctx.units
        if u.importance >= 0.6
        and u.kind
        in {
            "story",
            "answer",
            "insight",
            "explanation",
            "claim",
            "example",
            "joke",
            "debate",
            "conclusion",
        }
    ]
    for s0, s1, origin in spans:
        s0 = max(0, min(s0, len(sents) - 1))
        s1 = max(s0 + 1, min(s1, len(sents)))
        while s1 < len(sents) and sents[s1 - 1].end - sents[s0].start < d.min:
            s1 += 1
        while s1 - s0 > 1 and sents[s1 - 1].end - sents[s0].start > d.max * 1.15:
            s1 -= 1
        seeds.append((s0, s1, origin))
    return seeds


def select_diverse(
    scored: list[tuple[float, int, int, list[str]]],
    index: EvidenceIndex,
    count: int,
) -> list[tuple[float, int, int, list[str]]]:
    sents = index.sentences
    n_topics = max(1, len(index.structure.topics))
    cap = max(3, count // n_topics + 2)
    chosen: list[tuple[float, int, int, list[str]]] = []
    per_topic: dict[str | None, int] = {}

    def topic_of(s0: int, s1: int) -> str | None:
        ids = index.lexical_topic_ids(s0, s1)
        return ids[0] if ids else None

    def clashes(s0: int, s1: int) -> bool:
        a0, a1 = sents[s0].start, sents[s1 - 1].end
        for _, c0, c1, _ in chosen:
            b0, b1 = sents[c0].start, sents[c1 - 1].end
            inter = min(a1, b1) - max(a0, b0)
            if inter > 0 and (iou(a0, a1, b0, b1) > 0.35 or inter / min(a1 - a0, b1 - b0) > 0.6):
                return True
        return False

    for use_cap in (True, False):
        for item in scored:
            if len(chosen) >= count:
                return chosen
            _, s0, s1, _ = item
            if item in chosen or clashes(s0, s1):
                continue
            topic = topic_of(s0, s1)
            if use_cap and per_topic.get(topic, 0) >= cap:
                continue
            chosen.append(item)
            per_topic[topic] = per_topic.get(topic, 0) + 1
    return chosen


class CandidatesStage(Stage):
    name = "candidates"
    version = "4"
    scope = "job"
    deps = EVIDENCE_DEPS
    description = "local heuristic prefilter"

    def config_slice(self, ctx: RunContext) -> Any:
        return {
            "prefilter_count": ctx.cfg.discovery.prefilter_count,
            "selection_mode": ctx.cfg.discovery.selection_mode,
            "replay": clean_heatmap(ctx.source.user_metadata.get("replay_heatmap")),
            "profile": profile_slice(
                ctx.cfg.profile, "clip_duration", "topics_prioritize", "topics_avoid"
            ),
        }

    def run(
        self, ctx: RunContext, inputs: Mapping[str, StageOutput], out_dir: Path
    ) -> dict[str, Any]:
        index = load_index(ctx, inputs)
        profile = ctx.cfg.profile
        scorer = WindowScorer(index, profile)
        origins: dict[tuple[int, int], set[str]] = {}
        for s0, s1 in generate_windows(index, profile):
            origins.setdefault((s0, s1), set()).add("heuristic")
        for s0, s1, origin in seed_windows(index, profile):
            origins.setdefault((s0, s1), set()).add(origin)
        scored: list[tuple[float, int, int, list[str]]] = []
        feats: dict[tuple[int, int], CandidateFeatures] = {}
        replay = clean_heatmap(ctx.source.user_metadata.get("replay_heatmap"))
        replay_weight = {"ai": 0.0, "mixed": 0.25, "replay": 0.65}[ctx.cfg.discovery.selection_mode]
        for s0, s1 in origins:
            f, flags = scorer.features(s0, s1)
            interest = replay_interest(
                replay, index.sentences[s0].start, index.sentences[s1 - 1].end
            )
            f = f.model_copy(update={"replay_interest": interest})
            if interest >= 0.6 and replay_weight:
                origins[(s0, s1)].add("youtube_replay")
            seeded = origins[(s0, s1)] - {"heuristic"}
            bonus = 0.05 if seeded else 0.0
            feats[(s0, s1)] = f
            scored.append(
                (scorer.score(f, flags) + bonus + replay_weight * interest, s0, s1, flags)
            )
        scored.sort(key=lambda x: (-x[0], x[1], x[2]))
        chosen = select_diverse(scored, index, ctx.cfg.discovery.prefilter_count)
        chosen.sort(key=lambda x: (x[1], x[2]))
        sents = index.sentences
        candidates = []
        for n, (score, s0, s1, flags) in enumerate(chosen, start=1):
            topic_ids = index.lexical_topic_ids(s0, s1)
            candidates.append(
                Candidate(
                    id=f"c{n:03d}",
                    start=sents[s0].start,
                    end=sents[s1 - 1].end,
                    sentence_start=s0,
                    sentence_end=s1,
                    topic_id=topic_ids[0] if topic_ids else None,
                    unit_ids=[u.id for u in index.units_overlapping(s0, s1)],
                    origin=sorted(origins[(s0, s1)]),
                    features=feats[(s0, s1)],
                    heuristic_score=round(score, 5),
                    flags=flags,
                )
            )
        write_model(
            out_dir / CANDIDATES_FILE,
            CandidateSet(candidates=candidates, windows_considered=len(origins)),
        )
        by_origin: dict[str, int] = {}
        for c in candidates:
            for o in c.origin:
                by_origin[o] = by_origin.get(o, 0) + 1
        return {
            "windows": len(origins),
            "candidates": len(candidates),
            "by_origin": by_origin,
            "top_score": max((c.heuristic_score for c in candidates), default=0.0),
        }


def candidate_map(cands: CandidateSet) -> dict[str, Candidate]:
    return {c.id: c for c in cands.candidates}
