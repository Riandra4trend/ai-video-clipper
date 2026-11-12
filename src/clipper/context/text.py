"""Language-light text utilities: tokenization, TF-IDF, similarity, discourse cues.

Lexicons cover English and Indonesian (the primary content languages); everything degrades
gracefully for other languages (cues simply do not fire, TF-IDF still works).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence

_TOKEN_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?|\d+(?:[.,]\d+)?", re.UNICODE)
TERMINAL_RE = re.compile(r"[.!?…。！？]+[\"'”’)\]]*$")
_ABBREVIATIONS = {
    "mr.",
    "mrs.",
    "ms.",
    "dr.",
    "prof.",
    "st.",
    "vs.",
    "etc.",
    "e.g.",
    "i.e.",
    "u.s.",
    "u.k.",
    "jr.",
    "sr.",
    "no.",
    "approx.",
    "dll.",
    "dsb.",
    "yth.",
    "bpk.",
}
NO_SPACE_LANGS = {"zh", "ja", "th", "lo", "my", "km", "bo"}

STOPWORDS = frozenset(
    """
    a about above after again against all also am an and any are aren't as at be because been
    before being below between both but by can can't cannot could couldn't did didn't do does
    doesn't doing don't down during each few for from further get got gonna had hadn't has
    hasn't have haven't having he he'd he'll he's her here here's hers herself him himself his
    how how's i i'd i'll i'm i've if in into is isn't it it's its itself just know let's like
    me more most mustn't my myself no nor not now of off on once only or other ought our ours
    ourselves out over own really right same say said she she'd she'll she's should shouldn't
    so some such than that that's the their theirs them themselves then there there's these
    they they'd they'll they're they've thing things think this those through to too um uh
    under until up us very was wasn't we we'd we'll we're we've well were weren't what what's
    when when's where where's which while who who's whom why why's will with won't would
    wouldn't yeah yes you you'd you'll you're you've your yours yourself yourselves okay ok
    going go actually kind sort lot mean
    ada adalah agar akan aku anda apa apakah atau bagaimana bahwa banyak bisa belum dalam dan
    dari dengan di dia ini itu jadi juga kalau kami kamu karena ke kita lagi lalu mana masih
    mau mereka nah oleh pada para saja saya sangat sebagai sedang sekali semua seperti sih
    sudah tapi tetapi tidak udah untuk ya yang yg gitu gini kayak aja deh dong kan kok loh
    """.split()
)

CONNECTORS = frozenset(
    """
    and but so because also then which or plus anyway anyways besides however therefore
    otherwise meanwhile although though whereas
    dan tapi tetapi jadi karena terus lalu makanya nah kemudian sehingga namun padahal
    """.split()
)
DISCOURSE_MARKERS = frozenset(
    """
    okay ok oh um uh uhm hmm yeah yes yep right well alright like
    oke ya iya eh ehm
    """.split()
)
REFERENTIALS = frozenset(
    """
    that this it he she they those these them him her his there such
    itu ini dia mereka tersebut begitu gitu
    """.split()
)
QUESTION_WORDS = frozenset(
    """
    what why how when where who which whom whose is are do does did can could would should will
    have has apa mengapa kenapa bagaimana gimana kapan dimana mana siapa apakah berapa bisakah
    """.split()
)
HOOK_CUES = frozenset(
    """
    never always nobody everyone everybody secret truth mistake mistakes biggest worst best
    most first last only surprising surprised crazy insane incredible shocking actually wrong
    myth lie lies problem why how imagine story remember changed life dangerous scary amazing
    weird hardest easiest real reality
    tidak pernah selalu rahasia kebenaran salah kesalahan terbesar terburuk terbaik pertama
    terakhir hanya mengejutkan gila luar biasa sebenarnya mitos bohong masalah bayangkan cerita
    ingat berubah hidup bahaya seram aneh tersulit nyata
    """.split()
)


def tokenize(text: str) -> list[str]:
    return [t.lower().replace("’", "'") for t in _TOKEN_RE.findall(text)]


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if len(t) > 2 and t not in STOPWORDS and not t.isdigit()]


def is_terminal(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if stripped.lower() in _ABBREVIATIONS:
        return False
    return bool(TERMINAL_RE.search(stripped))


def join_words(words: Iterable[str], language: str | None) -> str:
    sep = "" if (language or "").split("-")[0] in NO_SPACE_LANGS else " "
    text = sep.join(w.strip() for w in words if w.strip())
    return re.sub(r"\s+([,.;:!?…%)\]])", r"\1", text)


def first_tokens(text: str, n: int) -> list[str]:
    return tokenize(text)[:n]


def starts_with_connector(text: str) -> bool:
    """True when the first word after leading discourse markers ("okay", "yeah", "well"...)
    is a connector: "Okay, so then, but..." depends on what came before."""
    toks = first_tokens(text, 6)
    k = 0
    while k < len(toks) - 1 and toks[k] in DISCOURSE_MARKERS:
        k += 1
    return bool(toks) and toks[k] in CONNECTORS


def has_leading_reference(text: str, window: int = 4) -> bool:
    return any(t in REFERENTIALS for t in first_tokens(text, window))


def looks_like_question(text: str) -> bool:
    stripped = text.strip()
    if stripped.endswith(("?", "？")):
        return True
    toks = first_tokens(stripped, 1)
    return bool(toks) and toks[0] in QUESTION_WORDS and not is_terminal(stripped)


def hook_cue_score(text: str) -> float:
    """0..1 lexical hook strength of an opening line."""
    toks = tokenize(text)
    if not toks:
        return 0.0
    score = 0.0
    cues = sum(1 for t in toks if t in HOOK_CUES)
    score += min(0.45, 0.15 * cues)
    if looks_like_question(text):
        score += 0.2
    if any(t in {"you", "your", "kamu", "anda", "kalian"} for t in toks):
        score += 0.1
    if any(ch.isdigit() for ch in text):
        score += 0.1
    if 5 <= len(toks) <= 18:
        score += 0.15
    elif len(toks) > 30:
        score -= 0.1
    return max(0.0, min(1.0, score))


class TfIdf:
    """Small TF-IDF model over a document collection (sentences or windows)."""

    def __init__(self, documents: Sequence[Sequence[str]]) -> None:
        self.n_docs = max(1, len(documents))
        df: Counter[str] = Counter()
        for doc in documents:
            df.update(set(doc))
        self.idf = {t: math.log((1 + self.n_docs) / (1 + c)) + 1.0 for t, c in df.items()}

    def vector(self, tokens: Iterable[str]) -> dict[str, float]:
        tf = Counter(tokens)
        if not tf:
            return {}
        vec = {t: (1 + math.log(c)) * self.idf.get(t, 1.0) for t, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values()))
        return {t: v / norm for t, v in vec.items()} if norm else {}

    def top_terms(self, tokens: Iterable[str], k: int) -> list[str]:
        vec = self.vector(tokens)
        return [t for t, _ in sorted(vec.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(t, 0.0) for t, v in a.items())
