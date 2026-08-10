import pytest

from offerlens.document_loader import DocumentParseError, extract_text


def test_extract_utf8_text_resume() -> None:
    content = "张同学\nPython 开发工程师\n使用 FastAPI 完成课程管理系统接口开发。".encode()

    assert "FastAPI" in extract_text("resume.txt", content)


def test_reject_unsupported_file() -> None:
    with pytest.raises(DocumentParseError, match="不支持"):
        extract_text("resume.exe", b"not a resume")


def test_normalizes_pdf_style_character_spacing() -> None:
    content = "张 三\nP y t h o n 开 发\n使 用 L a n g C h a i n 构 建 智 能 体 项 目。".encode()

    parsed = extract_text("resume.txt", content)

    assert "张三" in parsed
    assert "Python" in parsed
    assert "开发" in parsed
    assert "LangChain" in parsed
    assert "构建智能体项目" in parsed
