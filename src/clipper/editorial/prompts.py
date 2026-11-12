"""Prompt templates for the reasoning layer. Bump PROMPT_VERSION on any wording change:
it is part of stage fingerprints and LLM cache keys."""

from __future__ import annotations

from clipper.schemas.context import EditorialProfile

PROMPT_VERSION = "1"

LANGUAGE_NAMES = {
    "en": "English",
    "id": "Indonesian",
    "ms": "Malay",
    "es": "Spanish",
    "pt": "Portuguese",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "nl": "Dutch",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
    "hi": "Hindi",
    "ar": "Arabic",
    "ru": "Russian",
    "tr": "Turkish",
    "vi": "Vietnamese",
    "th": "Thai",
    "tl": "Tagalog",
}

SYSTEM_EDITOR = """\
You are a senior video editor and story producer. You turn long-form conversations \
(podcasts, interviews, webinars, lectures) into short clips that are compelling, complete and \
faithful to the original meaning.

Ground rules:
- Use only the evidence provided: transcript sentences (numeric ids, speakers, timestamps) and \
analysis notes. Never invent quotes, facts, names or events.
- Reference sentences by their exact numeric ids. A clip is one contiguous range of sentence ids.
- A good clip works on its own: a viewer who has not seen the rest of the video understands it, \
it opens with a hook, it reaches a payoff or conclusion, and it does not end mid-thought.
- Never recommend a cut that changes what a speaker meant (dropping a qualification, negation, \
joke setup, sarcasm cue or the question an answer responds to).
- Speaker labels come from automatic diarization and may be wrong; treat them as hints.
- Answer with one JSON object matching the required schema. No markdown, no commentary."""


def language_name(code: str | None) -> str:
    if not code:
        return "the transcript's language"
    return LANGUAGE_NAMES.get(code.split("-")[0].lower(), code)


def profile_brief(profile: EditorialProfile) -> str:
    lines = [f"- Target audience: {profile.target_audience}"]
    if profile.content_category:
        lines.append(f"- Content category: {profile.content_category}")
    if profile.tone:
        lines.append(f"- Preferred tone: {profile.tone}")
    if profile.brand_name or profile.brand_description:
        brand = profile.brand_name or ""
        if profile.brand_description:
            brand = f"{brand} - {profile.brand_description}" if brand else profile.brand_description
        lines.append(f"- Brand/channel: {brand}")
    lines.append(f"- Platforms: {', '.join(profile.platforms)}")
    d = profile.clip_duration
    lines.append(f"- Clip duration: {d.min:.0f}-{d.max:.0f} s (ideal about {d.target:.0f} s)")
    if profile.topics_prioritize:
        lines.append(f"- Prioritize topics: {'; '.join(profile.topics_prioritize)}")
    if profile.topics_avoid:
        lines.append(f"- Avoid topics: {'; '.join(profile.topics_avoid)}")
    if profile.instructions:
        lines.append(f"- Editorial instructions: {profile.instructions.strip()}")
    return "\n".join(lines)


GLOBAL_MAP = """\
Task: build a semantic map of the video so later steps can choose clips with full context.

{meta}
{chunk_note}
Produce:
- content_type: podcast, interview, panel, webinar, lecture, presentation, vlog, ...
- summary: at most 120 words on what the video is about and how it unfolds.
- main_topics: 3-8 short phrases.
- structure: one paragraph describing the flow (intro, segments, transitions, conclusion).
- topics: contiguous, chronological segments covering the transcript shown; title (max 8 \
words), start_sentence/end_sentence (inclusive ids), 1-2 sentence summary, subtopics, \
importance 0-1.
- units: the important narrative units (stories, questions, answers, claims, explanations, \
examples, insights, jokes, conclusions, debates). For each: ref (u1, u2, ...), kind, \
start/end sentence (inclusive), one-sentence summary, importance 0-1, depends_on (refs of \
earlier units needed to understand it, e.g. the question an answer responds to, or a story \
setup), pays_off (refs of earlier setups this unit resolves), standalone (true if it is \
understandable alone). Roughly one unit per 1-2 minutes of content; skip filler.
- highlights: the {n_highlights} most clip-worthy moments (start/end inclusive, reason max 20 \
words, strength 0-1). A highlight must include its own setup and payoff.
- speakers: role per speaker label (host, guest, interviewer, panelist, presenter, audience, \
unknown); name only if stated in the transcript, else null.

Write titles and summaries in {language}.

Transcript ({n_sentences} sentences):
{transcript}"""

GLOBAL_MERGE = """\
Task: combine partial semantic maps of one long video (processed in {n_chunks} consecutive \
parts) into a single global description.

{meta}
Partial summaries in order:
{summaries}

Topic outline:
{outline}

Speaker roles seen in the parts:
{speakers}

Produce content_type, summary (max 150 words), main_topics (3-8), structure (one paragraph) \
and one role per speaker label (name only if stated). Write in {language}."""

DISCOVERY = """\
Task: quick editorial triage. Decide which candidate clips deserve deep verification.

Editorial brief:
{brief}

Video: {summary}

For each candidate: keep (true/false), priority 0-10 (expected quality as a standalone \
short), reason (max 25 words), and start_sentence/end_sentence (inclusive). You may move \
each boundary by at most {max_shift} sentences to start on a stronger hook or to end on the \
payoff; otherwise return the given boundaries. Do not keep candidates that need missing \
context, start mid-thought, stop before the payoff, repeat another candidate, or are \
off-brief. Return exactly one decision per candidate id below.

Candidates:
{candidates}"""

VERIFY = """\
Task: deep verification of one candidate clip. Decide whether it should be published, \
refine its exact boundaries and score it.

Editorial brief:
{brief}

Write title, hook_text and description in {language}.

Scores (0-10):
- hook: do the first ~3 seconds grab attention?
- standalone: understandable without the rest of the video?
- storytelling: setup, development and payoff?
- clarity: easy to follow and coherent?
- audience: relevant and valuable for the target audience?
- visual: suitable visuals per the visual notes (faces visible, no on-screen info lost)?
- novelty: a specific, surprising or unique insight rather than generic talk?

Rules:
- start_sentence/end_sentence (inclusive) must lie within the transcript shown. Start where \
the hook begins, end right after the payoff/conclusion. Do not end on an unanswered question. \
Avoid starting on a dangling reference ("that", "so", "and") unless the meaning stays clear.
- If you cannot judge completeness because essential setup or payoff is outside the shown \
transcript, answer verdict "need_more_context" and set more_context.before/after to how many \
extra sentences you need (each at most {max_more}); otherwise set both to 0 and reason to "".
- verdict "reject" when moving boundaries cannot fix the clip; rejection_codes from: \
missing_context, incomplete_explanation, cut_off_ending, misrepresentation, \
visual_info_missing, avoid_topic, low_score. Empty list when approving.
- misrepresentation_risk 0-1: how likely the cut changes the speaker's meaning. confidence 0-1.
- title: max 70 characters, specific and truthful. hook_text: optional on-screen opening line \
of at most 12 words, faithful to the clip ("" if none). description: 1-2 sentences.
- reasons: up to 4 short bullets. context_dependencies: what outside context the clip relies \
on (empty if none). editing_notes: optional concrete suggestions. broll: optional b-roll \
ideas tied to sentence ranges. hashtags: up to 5, without '#'.

Candidate {candidate_id} (duration {duration:.0f} s; local flags: {flags}):
{pack}"""
