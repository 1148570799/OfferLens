from __future__ import annotations

from io import BytesIO
from pathlib import Path

from docx import Document
from pypdf import PdfReader

from offerlens.text_utils import normalize_text


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


class DocumentParseError(ValueError):
    """Raised when an uploaded resume cannot be converted to text."""


def extract_text(filename: str, content: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise DocumentParseError(f"不支持 {suffix or '未知'} 格式，请上传：{supported}")

    try:
        if suffix == ".pdf":
            text = _read_pdf(content)
        elif suffix == ".docx":
            text = _read_docx(content)
        else:
            text = _decode_text(content)
    except Exception as exc:
        raise DocumentParseError(f"无法解析 {filename}：{exc}") from exc

    cleaned = normalize_text(text)
    if len(cleaned) < 30:
        raise DocumentParseError("文档中没有读取到足够文字；扫描版 PDF 请先进行 OCR。")
    return cleaned


def _read_pdf(content: bytes) -> str:
    reader = PdfReader(BytesIO(content))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def _read_docx(content: bytes) -> str:
    document = Document(BytesIO(content))
    paragraphs = [paragraph.text for paragraph in document.paragraphs]
    table_cells = [
        cell.text
        for table in document.tables
        for row in table.rows
        for cell in row.cells
    ]
    return "\n".join(paragraphs + table_cells)


def _decode_text(content: bytes) -> str:
    for encoding in ("utf-8-sig", "gb18030", "utf-16"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DocumentParseError("文本编码无法识别，请将文件保存为 UTF-8。")
