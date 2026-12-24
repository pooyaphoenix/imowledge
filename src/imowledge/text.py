"""Text normalization, including Persian/Arabic variants."""

import re
import unicodedata

_MAP = str.maketrans(
    "يىكةأإٱ۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩\u200c",
    "ییکهااا01234567890123456789 ",
    "\u0640\u064b\u064c\u064d\u064e\u064f\u0650\u0651\u0652",
)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_MAP).casefold()
    return " ".join(text.split())


def tokens(text: str) -> list[str]:
    return re.findall(r"\w+", normalize(text))
