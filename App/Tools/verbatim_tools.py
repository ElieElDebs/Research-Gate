"""Deterministic verification of the quotes given by the LLM.

Both texts are reduced to a canonical form, character by character, while keeping the
position of each character in the source: a match can therefore be located precisely.
"""

import unicodedata
from collections import Counter
from dataclasses import dataclass

from rapidfuzz import fuzz

from App.Schemas.paper_extraction import MatchType

DASHES = set("-\u2010\u2011\u2012\u2013\u2014\u2015\u2212\ufe63\uff0d")
QUOTES = set(
    "'\"`\u00b4\u2018\u2019\u201a\u201b\u201c\u201d\u201e\u201f\u00ab\u00bb\u2032\u2033"
)
NEGATIONS = {
    "not", "no", "never", "without", "cannot", "neither", "nor", "none", "cant", "dont",
    "doesnt", "didnt", "isnt", "arent", "wasnt", "werent", "wont", "fail", "fails", "failed",
}  # fmt: skip


@dataclass(frozen=True)
class NormalizedText:
    text: str
    index: list[
        int
    ]  # index[i]: position in the source of the i-th normalized character


@dataclass(frozen=True)
class VerbatimMatch:
    match_type: MatchType
    score: float
    start: int | None = None  # span in the source text
    end: int | None = None
    note: str | None = None


def _fold(char: str) -> str:
    """Ligatures, full-width forms, case and accents of a single character."""
    folded = unicodedata.normalize("NFKD", char)
    if folded[0].isalpha():  # only letters: dropping the bar of "≠" would give "="
        folded = "".join(c for c in folded if not unicodedata.combining(c))
    else:
        folded = unicodedata.normalize("NFKC", char)
    return folded.casefold()


def normalize_text(source: str) -> NormalizedText:
    """Reduces a text to its canonical form.

    - Unicode: ligatures, accents, case, invisible characters;
    - quotation marks and white space (including line breaks) are removed;
    - dashes are unified, and removed between two letters: "frame-\\nwork",
      "neuro-\\nsymbolic" and "neuro-symbolic" then match however the line was cut.
      The sign of "-0.5" and the dash of "GPT-4" are kept.
    """
    chars: list[tuple[str, int]] = []
    for i, char in enumerate(source):
        if (
            char in QUOTES
            or char.isspace()
            or unicodedata.category(char) in ("Cf", "Cc")
        ):
            continue
        if char in DASHES:
            chars.append(("-", i))
        elif unicodedata.combining(char) and chars and chars[-1][0].isalpha():
            continue
        else:
            chars.extend((c, i) for c in _fold(char) if not c.isspace())
    kept = [
        (c, i)
        for k, (c, i) in enumerate(chars)
        if not (
            c == "-"
            and 0 < k < len(chars) - 1
            and chars[k - 1][0].isalpha()
            and chars[k + 1][0].isalpha()
        )
    ]
    return NormalizedText("".join(c for c, _ in kept), [i for _, i in kept])


def _critical_tokens(text: str) -> tuple[Counter, Counter]:
    """Counts the numbers and the negations of a text."""
    chars = [" " if c in DASHES else c for c in text if c not in QUOTES]
    words, current = [], ""
    for k, c in enumerate(chars):
        inside_number = (
            c in ".,"
            and current[-1:].isdigit()
            and "".join(chars[k + 1 : k + 2]).isdigit()
        )
        if c.isalnum() or inside_number:
            current += c.casefold()
        elif current:
            words.append(current)
            current = ""
    words.append(current)
    numbers = Counter(w for w in words if any(c.isdigit() for c in w))
    return numbers, Counter(w for w in words if w in NEGATIONS)


def _is_whole(source: str, start: int, end: int) -> bool:
    """Checks that a span does not start or end in the middle of a word."""
    return not (
        (start > 0 and source[start - 1].isalnum() and source[start].isalnum())
        or (end < len(source) and source[end].isalnum() and source[end - 1].isalnum())
    )


def verify_verbatim(
    verbatim: str,
    source: str,
    normalized_source: NormalizedText | None = None,
    hint: tuple[int, int] | None = None,
    threshold: float = 90.0,
    min_chars: int = 20,
) -> VerbatimMatch:
    """Looks for a quote in a text: exact normalized inclusion, then fuzzy fallback.

    A fuzzy match is refused if a number or a negation differs, since "12%" and "21%" or
    "is" and "is not" are nearly identical for a similarity score.

    Args:
        verbatim: Quote to verify.
        source: Text of the PDF.
        normalized_source: `normalize_text(source)`, to reuse it between quotes.
        hint: Span of the chunk cited by the LLM, preferred if there are several matches.
        threshold: Minimum rapidfuzz score, from 0 to 100, of a fuzzy match.
        min_chars: Quotes shorter than this once normalized prove nothing.
    """
    needle = normalize_text(verbatim).text.strip(".")
    hay = normalized_source or normalize_text(source)
    if len(needle) < min_chars:
        return VerbatimMatch("not_found", 0.0, note="verbatim_too_short")

    spans, position = [], hay.text.find(needle)
    while position != -1:
        span = (hay.index[position], hay.index[position + len(needle) - 1] + 1)
        if _is_whole(source, *span):
            spans.append(span)
        position = hay.text.find(needle, position + 1)
    if spans:
        lo, hi = hint or (0, len(source))
        start, end = next((s for s in spans if lo <= s[0] < hi), spans[0])
        return VerbatimMatch("exact_normalized", 100.0, start, end)

    if len(needle) >= len(hay.text):
        return VerbatimMatch("not_found", 0.0, note="longer_than_source")
    found = fuzz.partial_ratio_alignment(needle, hay.text)
    if found is None or found.dest_end <= found.dest_start:
        return VerbatimMatch("not_found", 0.0)
    start, end = hay.index[found.dest_start], hay.index[found.dest_end - 1] + 1
    while start > 0 and not source[start - 1].isspace():
        start -= 1
    while end < len(source) and not source[end].isspace():
        end += 1
    score = round(found.score, 2)
    if score < threshold:
        return VerbatimMatch("not_found", score, start, end, "below_threshold")
    numbers, negations = _critical_tokens(verbatim)
    source_numbers, source_negations = _critical_tokens(source[start:end])
    if numbers - source_numbers:  # the source may contain more, such as "[12]"
        return VerbatimMatch("not_found", score, start, end, "number_mismatch")
    if negations != source_negations:
        return VerbatimMatch("not_found", score, start, end, "negation_mismatch")
    return VerbatimMatch("partial_fallback", score, start, end)
