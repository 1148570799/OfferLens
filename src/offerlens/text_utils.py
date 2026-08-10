from __future__ import annotations

import re
import unicodedata


_CJK_RANGE = r"\u3400-\u4dbf\u4e00-\u9fff"


def normalize_text(text: str) -> str:
    """Normalize PDF-style spacing while preserving readable line boundaries."""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\u00ad", "")
    normalized = re.sub(r"[\u200b-\u200d\ufeff]", "", normalized)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")

    # Some Chinese PDFs extract every glyph as a separate token: 人 工 智 能.
    normalized = re.sub(
        rf"(?<=[{_CJK_RANGE}])[ \t]+(?=[{_CJK_RANGE}])",
        "",
        normalized,
    )

    # Recover letter-spaced technical terms such as P y t h o n and L a n g C h a i n.
    normalized = re.sub(
        r"\b(?:[A-Za-z0-9+#][ \t]){2,}[A-Za-z0-9+#]\b",
        lambda match: re.sub(r"[ \t]+", "", match.group(0)),
        normalized,
    )
    normalized = re.sub(
        r"\b[A-Z][ \t][A-Z]\b",
        lambda match: re.sub(r"[ \t]+", "", match.group(0)),
        normalized,
    )

    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in normalized.splitlines()]
    return "\n".join(line for line in lines if line)


def compact_for_matching(text: str) -> str:
    """Remove layout whitespace for matching text extracted from difficult PDFs."""
    return re.sub(r"\s+", "", normalize_text(text))
