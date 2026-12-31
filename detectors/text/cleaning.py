"""Text cleaning, applied identically to human and AI texts, in training and in the API.

It removes traits that come from how a dataset was collected (line wrapping, quote style, spaces
before punctuation, Markdown), because a model would learn those instead of the writing.
"""

import re
import unicodedata

CHARACTERS = str.maketrans(
    {
        **dict.fromkeys("\u2018\u2019\u201a\u201b\u2032`\u00b4", "'"),
        **dict.fromkeys('"\u201c\u201d\u201e\u201f\u2033\u00ab\u00bb', " "),
        **dict.fromkeys("-\u2010\u2011\u2012\u2013\u2014\u2015\u2212", " "),
        **dict.fromkeys("*#_~|", " "),  # Markdown
    }
)
WHITESPACE = re.compile(r"\s+")
SPACE_BEFORE = re.compile(r"\s+([,.;:!?%)\]}]|n't\b|'(?:s|t|re|ve|ll|d|m)\b)")
SPACE_AFTER = re.compile(r"([(\[{])\s+")

# Phrases in which an AI names itself. A text that has one needs no detector.
GIVEAWAY = re.compile(
    r"\bas an? (?:artificial intelligence|ai|(?:large )?language model)\b"
    r"|\bi(?:'m| am) (?:just |only )?an? (?:artificial intelligence|ai|(?:large )?language model)\b"
    r"|\bi(?:'m| am) sorry,? but i (?:can(?:'t|not)|am unable)"
    r"|\bi can(?:not|'t) (?:fulfill|provide|assist|generate)\b",
    re.IGNORECASE,
)
# An assistant's opening line, such as "Sure! Here is a possible abstract:"
OPENING = re.compile(
    r"^\s*(?:(?:sure|certainly|of course|absolutely)[,.!:]\s*)?"
    r"(?:here(?:'s| is| are)\b[^:\n]{0,160}:\s*)?",
    re.IGNORECASE,
)


def clean(text: str) -> str:
    """One line of plain text with no double quotes or dashes and with uniform spacing."""
    text = unicodedata.normalize("NFKC", text).translate(CHARACTERS)
    text = "".join(c for c in text if c.isspace() or unicodedata.category(c)[0] != "C")
    text = SPACE_BEFORE.sub(r"\1", text)
    text = SPACE_AFTER.sub(r"\1", text)
    return WHITESPACE.sub(" ", text).strip()


def strip_opening(text: str) -> str:
    """Remove an assistant's opening line from raw text. Used only to prepare datasets."""
    return OPENING.sub("", text.replace("\u2019", "'"), count=1)
