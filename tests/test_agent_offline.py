from pathlib import Path

from offerlens.agent import JobAnalysisAgent
from offerlens.config import Settings
from offerlens.knowledge_base import LocalKnowledgeBase


def test_agent_has_offline_fallback(tmp_path: Path) -> None:
    (tmp_path / "guide.md").write_text(
        "# 简历指南\n\n简历项目应展示 Python 技术方案、个人动作和结果。",
        encoding="utf-8",
    )
    settings = Settings(
        api_key="",
        base_url="https://api.deepseek.com",
        model="deepseek-chat",
        knowledge_base_dir=tmp_path,
    )
    agent = JobAnalysisAgent(settings, LocalKnowledgeBase(tmp_path))

    result = agent.run(
        resume_text="使用 Python 和 FastAPI 开发接口，完成 RAG 课程项目。",
        job_description="岗位要求熟悉 Python、FastAPI、Docker、RAG，并具备项目经验。",
    )

    assert result.used_llm is False
    assert "岗位匹配与简历优化报告" in result.report
    assert "Docker" in result.match.missing_skills
