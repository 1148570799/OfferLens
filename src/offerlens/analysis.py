from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from offerlens.text_utils import compact_for_matching, normalize_text


SKILL_ALIASES: dict[str, tuple[str, ...]] = {
    "Python": ("python",),
    "Java": ("java",),
    "Go": ("golang", "go语言"),
    "C++": ("c++", "cpp"),
    "JavaScript": ("javascript", "js"),
    "TypeScript": ("typescript", "ts"),
    "SQL": ("sql",),
    "MySQL": ("mysql",),
    "PostgreSQL": ("postgresql", "postgres"),
    "Redis": ("redis",),
    "MongoDB": ("mongodb",),
    "Elasticsearch": ("elasticsearch", "es搜索"),
    "Docker": ("docker",),
    "Kubernetes": ("kubernetes", "k8s"),
    "Linux": ("linux",),
    "Git": ("git",),
    "FastAPI": ("fastapi",),
    "Django": ("django",),
    "Flask": ("flask",),
    "Spring Boot": ("spring boot", "springboot"),
    "React": ("react",),
    "Vue": ("vue", "vue.js"),
    "LangChain": ("langchain",),
    "LangGraph": ("langgraph",),
    "RAG": ("rag", "检索增强生成"),
    "LLM": ("llm", "大语言模型", "大模型"),
    "Agent": ("agent", "智能体"),
    "Tool Calling": ("tool calling", "function calling", "工具调用"),
    "机器学习": ("机器学习", "machine learning"),
    "深度学习": ("深度学习", "deep learning"),
    "NLP": ("nlp", "自然语言处理"),
    "计算机视觉": ("计算机视觉", "computer vision"),
    "Transformer": ("transformer",),
    "CNN": ("cnn", "卷积神经网络"),
    "LSTM": ("lstm",),
    "PyTorch": ("pytorch",),
    "TensorFlow": ("tensorflow",),
    "scikit-learn": ("scikit-learn", "sklearn"),
    "NumPy": ("numpy",),
    "Pandas": ("pandas",),
    "OpenCV": ("opencv",),
    "XGBoost": ("xgboost",),
    "LightGBM": ("lightgbm",),
    "Hugging Face": ("hugging face", "huggingface"),
    "Spark": ("spark",),
    "Kafka": ("kafka",),
    "REST API": ("rest api", "restful"),
    "微服务": ("微服务", "microservice"),
    "AWS": ("aws",),
    "Azure": ("azure",),
    "CI/CD": ("ci/cd", "cicd", "持续集成"),
    "pytest": ("pytest",),
}


@dataclass(frozen=True)
class MatchResult:
    overall_score: int
    skill_coverage: int
    semantic_similarity: int
    required_skills: list[str]
    matched_skills: list[str]
    missing_skills: list[str]
    requirements: list[str]
    experience_requirement: str
    education_requirement: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def analyze_match(resume_text: str, job_description: str) -> MatchResult:
    required_skills = extract_skills(job_description)
    resume_skills = set(extract_skills(resume_text))
    matched_skills = [skill for skill in required_skills if skill in resume_skills]
    missing_skills = [skill for skill in required_skills if skill not in resume_skills]

    semantic = _semantic_similarity(resume_text, job_description)
    if required_skills:
        coverage = len(matched_skills) / len(required_skills)
        overall = 0.7 * coverage + 0.3 * semantic
    else:
        coverage = semantic
        overall = semantic

    return MatchResult(
        overall_score=round(overall * 100),
        skill_coverage=round(coverage * 100),
        semantic_similarity=round(semantic * 100),
        required_skills=required_skills,
        matched_skills=matched_skills,
        missing_skills=missing_skills,
        requirements=extract_requirement_sentences(job_description),
        experience_requirement=_extract_experience(job_description),
        education_requirement=_extract_education(job_description),
    )


def extract_skills(text: str) -> list[str]:
    normalized = normalize_text(text).casefold()
    compact = compact_for_matching(text).casefold()
    return [
        canonical
        for canonical, aliases in SKILL_ALIASES.items()
        if any(
            _contains_alias(normalized, alias.casefold())
            or _contains_compact_alias(compact, alias.casefold())
            for alias in aliases
        )
    ]


def extract_requirement_sentences(text: str, limit: int = 8) -> list[str]:
    lines = re.split(r"[\n；。]", text)
    markers = ("要求", "负责", "熟悉", "掌握", "具备", "经验", "优先", "能力", "本科", "学历")
    results: list[str] = []
    for raw_line in lines:
        line = re.sub(r"^[\s\-•*\d.、()（）]+", "", raw_line).strip()
        if len(line) < 6:
            continue
        if any(marker in line for marker in markers) or raw_line.strip().startswith(("-", "•", "*")):
            results.append(line)
        if len(results) >= limit:
            break
    return results or [line.strip() for line in lines if len(line.strip()) >= 6][:limit]


def _contains_alias(text: str, alias: str) -> bool:
    if re.fullmatch(r"[a-z0-9+#./ -]+", alias):
        pattern = rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])"
        return re.search(pattern, text) is not None
    return alias in text


def _contains_compact_alias(text: str, alias: str) -> bool:
    compact_alias = re.sub(r"\s+", "", alias)
    if len(compact_alias) < 3:
        return False
    return compact_alias in text


def _semantic_similarity(resume_text: str, job_description: str) -> float:
    resume = normalize_text(resume_text)
    job = normalize_text(job_description)
    if not resume or not job:
        return 0.0
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=1)
    matrix = vectorizer.fit_transform([resume, job])
    normal_score = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])

    compact_resume = compact_for_matching(resume_text)
    compact_job = compact_for_matching(job_description)
    compact_matrix = vectorizer.fit_transform([compact_resume, compact_job])
    compact_score = float(
        cosine_similarity(compact_matrix[0:1], compact_matrix[1:2])[0][0]
    )
    return max(normal_score, compact_score)


def _extract_experience(text: str) -> str:
    patterns = (
        r"(?:至少|不少于)?\s*(\d+)\s*年(?:以上)?(?:相关)?(?:工作|项目|开发)?经验",
        r"(\d+)\+?\s*years?",
    )
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return f"{match.group(1)} 年及相关要求"
    return "未明确说明"


def _extract_education(text: str) -> str:
    for degree in ("博士", "硕士", "本科", "大专"):
        if degree in text:
            return degree
    return "未明确说明"
