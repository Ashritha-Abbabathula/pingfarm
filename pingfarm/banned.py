"""Never pass on advice to use a pesticide that is not allowed.

Some of the public pages in our knowledge base are old and still recommend products India has since banned. The language
model copies what its sources say, so the check has to be in code, on the finished reply, whoever wrote it.

Where the list comes from (read on 9 December 2026; re-check before any real use):
  * https://farmerconnect.apeda.gov.in/Home/BannedPesticides
  * https://en.wikipedia.org/wiki/List_of_banned_and_restricted_pesticides_in_India (status "as of 31 March 2024")
The brand names Emisan (methoxy ethyl mercury chloride) and Agrosan GN (phenyl mercury acetate) are mapped by hand.

Not covered: products whose limits depend on the formulation (carbofuran other than 3% CG) or on other crops, and any
spelling missing from dose_pairs.PRODUCTS. This is a safety net, not a legal register.
"""
import re

from . import dose_pairs

# banned in India for manufacture, import or use
BANNED = {
    "alachlor", "aldicarb", "aldrin", "benomyl", "bhc", "carbaryl", "chlordane", "diazinon", "dichlorvos", "dicofol",
    "dieldrin", "dinocap", "emisan", "endosulfan", "endrin", "ethyl parathion", "fenarimol", "fenthion", "heptachlor",
    "lindane", "linuron", "maleic hydrazide", "methomyl", "methyl parathion", "pcnb", "phorate", "phosphamidon",
    "thiometon", "toxaphene", "triazophos", "trichlorfon", "tridemorph",
}
# allowed on some crops, but not on vegetables such as tomato and potato
NOT_ON_VEGETABLES = {"monocrotophos", "trifluralin", "ddt"}
BLOCKED = BANNED | NOT_ON_VEGETABLES
# notified in October 2023: not on fruits and vegetables eaten raw. Tomato often is, so the reply carries a warning.
RAW_VEGETABLE_CAUTION = {"dimethoate"}

# not on the lists above, but a poison a farmer should not handle on the strength of an old page
TOXIC_CAUTION = {"mercuric chloride"}
_LIST_NUMBER = re.compile(r"\s*\d+[.)]\s*")  # "7." left alone when the step it numbered is removed

ADVICE = "Please ask your local agriculture officer (Krishi Vigyan Kendra) for an allowed alternative."


def _why(name: str) -> str:
    return "it is banned in India" if name in BANNED else "it is not allowed on vegetables such as tomato and potato"


def blocked_in(text: str) -> dict[str, str]:
    """canonical name -> the word actually written, for every blocked product named in the text."""
    return {name: text[start:end] for start, end, name in dose_pairs.mentions(text) if name in BLOCKED}


def warning_for(question: str) -> str | None:
    """The farmer asks about a blocked product: say so straight away, whatever else the question is."""
    found = blocked_in(question)
    if not found:
        return None
    lines = [f"Do not use {word}: {_why(name)}." for name, word in found.items()]
    return " ".join(lines) + " " + ADVICE


def screen(reply: str, crop: str | None = None) -> tuple[str, list[str]]:
    """Drop every sentence that names a blocked product and say what was dropped. Returns (reply, removed names)."""
    removed: dict[str, str] = {}
    kept: list[str] = []
    begin = 0
    for cut in [m.end() for m in dose_pairs.SENTENCE_END.finditer(reply)] + [len(reply)]:
        piece = reply[begin:cut]
        begin = cut
        found = blocked_in(piece)
        if found:
            removed.update(found)
            if kept and _LIST_NUMBER.fullmatch(kept[-1]):
                kept.pop()
        else:
            kept.append(piece)
    out = reply
    if removed:
        out = "".join(kept).strip()
        note = " ".join(f"I left out advice about {word}: {_why(name)}." for name, word in removed.items())
        out = (out + "\n\n" if out else "") + note + " " + ADVICE
    if crop != "potato" and any(name in RAW_VEGETABLE_CAUTION for _, _, name in dose_pairs.mentions(out)):
        out += ("\n\nCaution: dimethoate (Rogor) is not allowed on vegetables eaten raw. "
                "Check with your agriculture officer before using it on tomato.")
    if any(name in TOXIC_CAUTION for _, _, name in dose_pairs.mentions(out)):
        out += ("\n\nCaution: mercuric chloride is a highly toxic mercury compound. Do not use it without advice "
                "from your agriculture officer.")
    return out, sorted(removed)
