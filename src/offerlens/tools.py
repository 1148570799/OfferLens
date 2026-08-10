from __future__ import annotations

import json

from langchain_core.tools import BaseTool, tool

from offerlens.analysis import MatchResult
from offerlens.knowledge_base import LocalKnowledgeBase


def build_analysis_tools(
    match: MatchResult,
    knowledge_base: LocalKnowledgeBase,
) -> list[BaseTool]:
    @tool
    def inspect_job_requirements(detail_level: str = "standard") -> str:
        """提取当前岗位的技能、经验、学历与职责要求，分析岗位时必须调用。"""
        payload = {
            "detail_level": detail_level,
            "required_skills": match.required_skills,
            "experience_requirement": match.experience_requirement,
            "education_requirement": match.education_requirement,
            "responsibilities_and_requirements": match.requirements,
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    @tool
    def calculate_resume_match(include_requirements: bool = True) -> str:
        """计算当前简历与岗位的可解释匹配度，返回命中和缺失技能，必须调用。"""
        payload = match.to_dict()
        if not include_requirements:
            payload.pop("requirements", None)
        return json.dumps(payload, ensure_ascii=False, indent=2)

    @tool
    def search_career_knowledge(query: str, top_k: int = 3) -> str:
        """从本地求职知识库检索简历写作、项目描述和岗位分析依据。"""
        results = knowledge_base.search(query, top_k=min(max(top_k, 1), 6))
        if not results:
            return "没有检索到相关知识，请换一个更具体的查询。"
        payload = [
            {
                "title": item.title,
                "source": item.source,
                "relevance": round(item.score, 4),
                "content": item.content,
            }
            for item in results
        ]
        return json.dumps(payload, ensure_ascii=False, indent=2)

    return [inspect_job_requirements, calculate_resume_match, search_career_knowledge]
