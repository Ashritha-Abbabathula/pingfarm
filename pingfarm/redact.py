"""Mask personal identifiers in a farmer's message before it is saved or sent to a language model.

Covers what people in India commonly type: email addresses, 10-digit mobile numbers (with or without +91),
12-digit Aadhaar numbers and PAN numbers. It is pattern matching, so it does NOT catch names or addresses.
"""
import re

PATTERNS = [
    ("[email]", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("[phone number]", re.compile(r"(?<!\d)(?:\+?91[ -]?|0)?[6-9]\d{4}[ -]?\d{5}(?!\d)")),
    ("[id number]", re.compile(r"(?<!\d)[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?!\d)")),  # Aadhaar
    ("[id number]", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.IGNORECASE)),  # PAN
]


def mask(text: str) -> str:
    for label, pattern in PATTERNS:
        text = pattern.sub(label, text)
    return text
