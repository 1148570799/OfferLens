from __future__ import annotations

from offerlens.analysis import MatchResult
from offerlens.knowledge_base import SearchResult


def build_offline_report(
    match: MatchResult,
    references: list[SearchResult],
) -> str:
    matched = _join_or_default(match.matched_skills, "暂无明确命中项")
    missing = _join_or_default(match.missing_skills, "暂无明显缺口")
    requirements = "\n".join(f"- {item}" for item in match.requirements)
    sources = "\n".join(
        f"- `{item.source}`：{item.title}（相关度 {item.score:.2f}）"
        for item in references
    ) or "- 本次未检索到相关条目"

    suggestions: list[str] = []
    for skill in match.missing_skills[:4]:
        suggestions.append(
            f"- **{skill}**：如果确实使用过，请补充到项目经历并写清场景、动作和结果；没有使用过则不要虚构。"
        )
    if not suggestions:
        suggestions.append("- 技能覆盖较完整，重点补充项目规模、个人职责和量化结果。")

    return f"""# 岗位匹配与简历优化报告

> 当前为本地分析报告。配置 DeepSeek API Key 后，可获得 Agent 基于工具调用生成的深度版本。

## 匹配概览

- 综合匹配度：**{match.overall_score}%**
- 技能覆盖率：**{match.skill_coverage}%**
- 文本相关度：**{match.semantic_similarity}%**
- 已匹配技能：{matched}
- 待补充技能：{missing}
- 经验要求：{match.experience_requirement}
- 学历要求：{match.education_requirement}

## 岗位要求

{requirements or '- 岗位描述中未提取到结构化要求'}

## 优化优先级

{chr(10).join(suggestions)}
- 将项目描述改为“业务背景 + 个人动作 + 技术方案 + 可量化结果”的结构。
- 保留与目标岗位直接相关的内容，弱化无法证明岗位胜任力的泛泛描述。
- 简历关键词必须建立在真实经历上，面试前为每个关键词准备可展开的项目证据。

## RAG 检索来源

{sources}
"""


def _join_or_default(items: list[str], default: str) -> str:
    return "、".join(items) if items else default
