from offerlens.analysis import analyze_match, extract_skills


def test_extract_skills_supports_chinese_and_english_terms() -> None:
    skills = extract_skills("使用 Python、FastAPI 构建 RAG 智能体，并通过 Docker 部署")

    assert skills == ["Python", "Docker", "FastAPI", "RAG", "Agent"]


def test_match_result_explains_skill_gap() -> None:
    resume = "熟悉 Python、FastAPI、Git，开发过 RAG 项目。"
    job = "要求熟悉 Python、FastAPI、LangGraph、Docker 和 RAG，本科及以上学历。"

    result = analyze_match(resume, job)

    assert result.required_skills == ["Python", "Docker", "FastAPI", "LangGraph", "RAG"]
    assert result.matched_skills == ["Python", "FastAPI", "RAG"]
    assert result.missing_skills == ["Docker", "LangGraph"]
    assert result.skill_coverage == 60
    assert result.education_requirement == "本科"
    assert 0 <= result.overall_score <= 100


def test_match_normalizes_character_spaced_pdf_text() -> None:
    resume = "P y t h o n  L a n g C h a i n  人 工 智 能  算 法  项 目"
    job = "要求熟悉 Python、LangChain、人工智能算法和项目开发。"

    result = analyze_match(resume, job)

    assert result.matched_skills == ["Python", "LangChain"]
    assert result.skill_coverage == 100
    assert result.semantic_similarity > 0
    assert result.overall_score > 0


def test_skill_matching_survives_line_broken_pdf_tokens() -> None:
    resume = "L\nL\nM 应 用\nA\ng\ne\nn\nt 项 目\nD o c k e r 部 署"
    job = "负责 LLM Agent 应用开发，要求熟悉 Docker 和 Kubernetes。"

    result = analyze_match(resume, job)

    assert result.required_skills == ["Docker", "Kubernetes", "LLM", "Agent"]
    assert result.matched_skills == ["Docker", "LLM", "Agent"]
    assert result.skill_coverage == 75
    assert result.overall_score > 0
