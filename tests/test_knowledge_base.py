from pathlib import Path

from offerlens.knowledge_base import LocalKnowledgeBase


def test_search_returns_relevant_source(tmp_path: Path) -> None:
    (tmp_path / "resume.md").write_text(
        "# 简历写作\n\n项目经历应包含技术方案和量化结果。", encoding="utf-8"
    )
    (tmp_path / "interview.md").write_text(
        "# 面试准备\n\n面试前需要准备自我介绍和项目追问。", encoding="utf-8"
    )
    knowledge_base = LocalKnowledgeBase(tmp_path)

    results = knowledge_base.search("如何优化简历项目经历", top_k=1)

    assert results
    assert results[0].source == "resume.md"
    assert results[0].score > 0
