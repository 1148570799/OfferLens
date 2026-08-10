from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from offerlens.agent import AgentResult, JobAnalysisAgent  # noqa: E402
from offerlens.config import Settings  # noqa: E402
from offerlens.document_loader import DocumentParseError, extract_text  # noqa: E402
from offerlens.knowledge_base import LocalKnowledgeBase  # noqa: E402


LOGO_PATH = PROJECT_ROOT / "assets" / "offerlens-logo.png"
ANALYSIS_VERSION = "2026.08.07.2"

st.set_page_config(
    page_title="OfferLens - 岗位分析智能体",
    page_icon=str(LOGO_PATH),
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: #f7f8f7; color: #202624; }
    [data-testid="stSidebar"] { background: #202624; }
    [data-testid="stSidebar"] * { color: #f4f6f5; }
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #dde3df;
        border-left: 4px solid #0f9d73;
        border-radius: 6px;
        padding: 14px 16px;
    }
    .skill-line {
        padding: 10px 12px;
        background: #ffffff;
        border-left: 3px solid #0f9d73;
        margin: 6px 0;
    }
    .skill-line.missing { border-left-color: #f06449; }
    h1, h2, h3 { letter-spacing: 0 !important; }
    .stButton button, .stDownloadButton button { border-radius: 6px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_knowledge_base(directory: str) -> LocalKnowledgeBase:
    return LocalKnowledgeBase(Path(directory))


def load_example() -> None:
    st.session_state["resume_text"] = (
        PROJECT_ROOT / "examples" / "sample_resume.txt"
    ).read_text(encoding="utf-8")
    st.session_state["job_description"] = (
        PROJECT_ROOT / "examples" / "sample_job_description.txt"
    ).read_text(encoding="utf-8")
    st.session_state["target_role"] = "AI 应用开发工程师"
    st.session_state.pop("analysis_result", None)


def render_sidebar(settings: Settings, knowledge_base: LocalKnowledgeBase) -> None:
    with st.sidebar:
        st.image(str(LOGO_PATH), width=86)
        st.subheader("OfferLens")
        if settings.has_api_key:
            st.success("DeepSeek 已连接")
        else:
            st.warning("本地分析模式")
        st.metric("知识库文档", knowledge_base.document_count)
        st.caption(f"模型：{settings.model}")
        with st.expander("数据与隐私"):
            st.write("本地模式不会发送简历；开启 AI 深度分析后，输入内容会提交给已配置的模型服务。")


def render_result(result: AgentResult) -> None:
    match = result.match
    st.divider()
    mode = "Agent + Tool Calling" if result.used_llm else "本地可解释分析"
    st.subheader("分析结果")
    st.caption(f"运行模式：{mode}")

    diagnostics = st.session_state.get("resume_diagnostics")
    if isinstance(diagnostics, dict):
        with st.expander("检查简历解析结果"):
            st.caption(
                f"来源：{diagnostics['source']} · "
                f"解析字符数：{diagnostics['characters']}"
            )
            st.code(diagnostics["preview"], language=None)

    if match.overall_score == 0:
        st.warning(
            "没有识别到简历与岗位的有效重合内容。请先展开“检查简历解析结果”；"
            "如果文字乱码或缺失，请改用 DOCX/TXT，扫描版 PDF 需要先做 OCR。"
        )

    score_col, coverage_col, semantic_col = st.columns(3)
    score_col.metric("综合匹配度", f"{match.overall_score}%")
    coverage_col.metric("技能覆盖率", f"{match.skill_coverage}%")
    semantic_col.metric("文本相关度", f"{match.semantic_similarity}%")
    st.progress(match.overall_score / 100)

    report_tab, gap_tab, evidence_tab, trace_tab = st.tabs(
        ["优化报告", "技能差距", "RAG 依据", "工具轨迹"]
    )
    with report_tab:
        st.markdown(result.report)
        st.download_button(
            "下载 Markdown 报告",
            data=result.report.encode("utf-8"),
            file_name="offerlens-analysis-report.md",
            mime="text/markdown",
            use_container_width=True,
        )

    with gap_tab:
        left, right = st.columns(2)
        with left:
            st.markdown("#### 已匹配")
            matched = "、".join(match.matched_skills) or "暂无明确命中项"
            st.markdown(f'<div class="skill-line">{matched}</div>', unsafe_allow_html=True)
        with right:
            st.markdown("#### 待补充")
            missing = "、".join(match.missing_skills) or "暂无明显缺口"
            st.markdown(
                f'<div class="skill-line missing">{missing}</div>',
                unsafe_allow_html=True,
            )
        st.markdown("#### 结构化岗位要求")
        for requirement in match.requirements:
            st.markdown(f"- {requirement}")

    with evidence_tab:
        if not result.references:
            st.info("本次没有检索到相关知识条目。")
        for item in result.references:
            with st.expander(f"{item.title} · {item.source} · {item.score:.2f}"):
                st.markdown(item.content)

    with trace_tab:
        if not result.used_llm:
            st.info("启用 AI 深度分析后，这里会展示模型请求和完成的工具调用。")
        elif not result.tool_trace:
            st.warning("模型生成了结果，但没有记录到工具调用。")
        for index, event in enumerate(result.tool_trace, start=1):
            label = "请求" if event.status == "requested" else "完成"
            with st.expander(f"{index}. {event.tool} · {label}"):
                st.code(event.summary, language="json")


settings = Settings.from_env()
knowledge_base = load_knowledge_base(str(settings.knowledge_base_dir))

if st.session_state.get("analysis_version") != ANALYSIS_VERSION:
    st.session_state.pop("analysis_result", None)
    st.session_state.pop("resume_diagnostics", None)
    st.session_state["analysis_version"] = ANALYSIS_VERSION

render_sidebar(settings, knowledge_base)

title_col, action_col = st.columns([5, 1])
with title_col:
    st.title("OfferLens")
    st.caption("RAG + Tool Calling 的岗位分析与简历优化智能体")
with action_col:
    st.write("")
    st.button("载入示例", on_click=load_example, use_container_width=True)

with st.form("analysis_form"):
    resume_col, job_col = st.columns(2)
    with resume_col:
        st.subheader("候选人简历")
        uploaded_file = st.file_uploader(
            "上传 PDF、DOCX、TXT 或 Markdown",
            type=["pdf", "docx", "txt", "md"],
        )
        resume_text_input = st.text_area(
            "或粘贴简历文本",
            key="resume_text",
            height=310,
            placeholder="教育经历、技能、项目经历、实习经历……",
        )

    with job_col:
        st.subheader("目标岗位")
        target_role = st.text_input(
            "岗位名称",
            key="target_role",
            placeholder="例如：AI 应用开发工程师",
        )
        job_description = st.text_area(
            "岗位描述（JD）",
            key="job_description",
            height=252,
            placeholder="粘贴岗位职责和任职要求……",
        )

    use_llm = st.toggle(
        "AI 深度分析",
        value=settings.has_api_key,
        disabled=not settings.has_api_key,
    )
    submitted = st.form_submit_button(
        "开始分析",
        type="primary",
        use_container_width=True,
    )

if submitted:
    try:
        resume_text = resume_text_input
        resume_source = "粘贴文本"
        if uploaded_file is not None:
            resume_text = extract_text(uploaded_file.name, uploaded_file.getvalue())
            resume_source = uploaded_file.name
        if len(resume_text.strip()) < 30:
            raise ValueError("请上传简历或粘贴至少 30 个字符的简历内容。")
        if len(job_description.strip()) < 30:
            raise ValueError("请粘贴至少 30 个字符的岗位描述。")

        st.session_state["resume_diagnostics"] = {
            "source": resume_source,
            "characters": len(resume_text),
            "preview": resume_text[:1200],
        }

        agent = JobAnalysisAgent(settings, knowledge_base)
        with st.spinner("正在分析岗位、检索知识库并生成报告……"):
            st.session_state["analysis_result"] = agent.run(
                resume_text=resume_text,
                job_description=job_description,
                target_role=target_role or "目标岗位",
                use_llm=use_llm,
            )
    except (DocumentParseError, ValueError) as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error(f"分析失败：{exc}")

result = st.session_state.get("analysis_result")
if isinstance(result, AgentResult):
    render_result(result)
