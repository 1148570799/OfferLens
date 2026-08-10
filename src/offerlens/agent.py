from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_deepseek import ChatDeepSeek

from offerlens.analysis import MatchResult, analyze_match
from offerlens.config import Settings
from offerlens.knowledge_base import LocalKnowledgeBase, SearchResult
from offerlens.reporting import build_offline_report
from offerlens.text_utils import normalize_text
from offerlens.tools import build_analysis_tools


SYSTEM_PROMPT = """你是一名严谨的校招岗位分析与简历优化顾问。
你的结论必须基于候选人的真实简历、岗位描述和工具返回结果，不得编造经历、指标或技能。
开始写报告前必须调用 inspect_job_requirements、calculate_resume_match，并至少调用一次
search_career_knowledge。最终使用中文 Markdown，保持具体、可执行、适合校招求职。
如果匹配工具返回 0 分，但简历原文中明显存在岗位技能，必须将其标记为解析或评分异常，
不得把错误的 0 分解释成候选人完全不匹配。

报告必须包含：
1. 岗位画像：核心职责、硬技能、软技能和隐含要求
2. 匹配诊断：优势、缺口、风险，并引用工具计算的分数
3. 简历优化：按优先级给出修改建议和可直接套用但需要候选人核实的表达模板
4. 项目经历优化：使用 STAR 或“背景-动作-结果”结构，不虚构量化数据
5. ATS 关键词：分为已具备、需补证据、不可强行添加
6. 面试准备：给出 5 个最可能追问的问题
7. RAG 依据：列出使用过的知识库来源
"""


@dataclass(frozen=True)
class ToolTrace:
    tool: str
    status: str
    summary: str


@dataclass(frozen=True)
class AgentResult:
    report: str
    match: MatchResult
    references: list[SearchResult]
    tool_trace: list[ToolTrace]
    used_llm: bool


class JobAnalysisAgent:
    def __init__(self, settings: Settings, knowledge_base: LocalKnowledgeBase):
        self.settings = settings
        self.knowledge_base = knowledge_base

    def run(
        self,
        resume_text: str,
        job_description: str,
        target_role: str = "目标岗位",
        use_llm: bool = True,
    ) -> AgentResult:
        resume_text = normalize_text(resume_text)
        job_description = normalize_text(job_description)
        match = analyze_match(resume_text, job_description)
        query = "简历优化 项目经历 ATS " + " ".join(match.missing_skills[:5])
        references = self.knowledge_base.search(query, self.settings.retrieval_top_k)

        if not use_llm or not self.settings.has_api_key:
            return AgentResult(
                report=build_offline_report(match, references),
                match=match,
                references=references,
                tool_trace=[],
                used_llm=False,
            )

        model = ChatDeepSeek(
            model=self.settings.model,
            api_key=self.settings.api_key,
            base_url=self.settings.base_url,
            temperature=0.2,
            max_retries=2,
        )
        tools = build_analysis_tools(match, self.knowledge_base)
        graph = create_agent(model=model, tools=tools, system_prompt=SYSTEM_PROMPT)
        request = _build_request(resume_text, job_description, target_role)
        state = graph.invoke({"messages": [{"role": "user", "content": request}]})
        messages = state["messages"]

        return AgentResult(
            report=_message_text(messages[-1]),
            match=match,
            references=references,
            tool_trace=_collect_tool_trace(messages),
            used_llm=True,
        )


def _build_request(resume_text: str, job_description: str, target_role: str) -> str:
    resume = resume_text[:14_000]
    job = job_description[:10_000]
    return f"""请分析下面的候选人与岗位，目标职位为：{target_role}。

<job_description>
{job}
</job_description>

<resume>
{resume}
</resume>

请先调用全部必要工具，再生成最终报告。任何改写模板中的数字都用 [待补充] 标记，除非原简历已经提供。
"""


def _message_text(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            item.get("text", str(item)) if isinstance(item, dict) else str(item)
            for item in content
        )
    return str(content)


def _collect_tool_trace(messages: list[Any]) -> list[ToolTrace]:
    trace: list[ToolTrace] = []
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                trace.append(
                    ToolTrace(
                        tool=call.get("name", "unknown_tool"),
                        status="requested",
                        summary=str(call.get("args", {}))[:180],
                    )
                )
        elif isinstance(message, ToolMessage):
            trace.append(
                ToolTrace(
                    tool=message.name or "tool",
                    status="completed",
                    summary=_message_text(message)[:180],
                )
            )
    return trace
