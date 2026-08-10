<p align="center">
  <img src="assets/offerlens-logo.png" width="150" alt="OfferLens logo">
</p>

<h1 align="center">OfferLens</h1>

<p align="center">基于 RAG + Tool Calling 的岗位分析与简历优化智能体</p>

OfferLens 将简历、岗位描述和本地求职知识库组合起来，生成可解释的匹配评分和简历优化报告。项目采用“确定性算法 + 智能体”的混合架构：匹配计算与检索由本地工具完成，DeepSeek 负责调用工具、综合证据并生成建议。

## 核心功能

- 支持 PDF、DOCX、TXT 和 Markdown 简历解析
- 提取岗位技能、职责、经验与学历要求
- 计算技能覆盖率、文本相关度和综合匹配度
- 基于本地知识库执行 RAG 检索并展示来源
- 使用 LangChain Agent 调用岗位分析、匹配计算和知识检索工具
- 在未配置 API Key 时自动降级为本地分析模式
- 展示工具调用轨迹并导出 Markdown 报告

## 系统架构

```mermaid
flowchart LR
    A[简历 PDF/DOCX/TXT] --> B[文档解析器]
    J[岗位描述 JD] --> C[岗位与匹配分析]
    B --> C
    K[本地求职知识库] --> R[TF-IDF 向量检索]
    C --> T[LangChain Tools]
    R --> T
    T <--> G[LangGraph Agent]
    D[DeepSeek] <--> G
    G --> O[优化报告与调用轨迹]
    C --> F[离线降级报告]
```

更详细的模块与执行流程见 [架构说明](docs/ARCHITECTURE.md)。

## 快速开始

### 1. 创建或进入环境

```powershell
conda activate langchain1.2
python --version
```



### 2. 安装依赖

```powershell
python -m pip install -r requirements.txt
```

### 3. 配置模型



```dotenv
DEEPSEEK_API_KEY=your_deepseek_api_key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-v4-flash
RAG_TOP_K=4
```

不配置 Key 也可以运行，系统会使用本地分析模式。

### 4. 启动应用

```powershell
streamlit run app.py
```

打开终端输出的本地地址，点击“载入示例”即可完成第一次演示。

### 5. 运行测试

```powershell
python -m pytest
```

## Tool Calling 设计

| 工具 | 职责 | 为什么交给工具 |
|---|---|---|
| `inspect_job_requirements` | 返回岗位技能、职责、经验与学历要求 | 输出结构固定、便于核验 |
| `calculate_resume_match` | 返回匹配分数、命中技能与技能缺口 | 避免让模型主观“心算”分数 |
| `search_career_knowledge` | 检索本地简历与面试知识库 | 为建议补充可追溯依据 |

LangChain 的 `create_agent` 在 LangGraph 循环中执行“模型决策 -> 工具调用 -> 工具结果 -> 最终回答”。系统提示要求模型先调用三个工具，并禁止编造候选人的经历和数据。

## 项目结构

```text
offerlens/
├── app.py                         # Streamlit 交互界面
├── assets/                        # 项目视觉资源
├── data/knowledge_base/           # 本地 RAG 知识库
├── examples/                      # 可直接演示的简历与 JD
├── src/offerlens/
│   ├── agent.py                   # Agent 创建、执行与轨迹采集
│   ├── analysis.py                # 岗位提取与可解释匹配算法
│   ├── config.py                  # 环境配置
│   ├── document_loader.py         # PDF/DOCX/TXT 解析
│   ├── knowledge_base.py          # 本地向量检索
│   ├── reporting.py               # 离线报告生成
│   └── tools.py                   # LangChain 工具定义
├── tests/                         # 离线单元测试
└── .github/workflows/tests.yml    # GitHub Actions
```

## 技术选型

- **Agent 编排：** LangChain 1.x + LangGraph
- **大模型：** DeepSeek，通过 `langchain-deepseek` 接入
- **RAG：** 字符 n-gram TF-IDF + 余弦相似度，中文友好且无需下载本地大模型
- **文档解析：** pypdf + python-docx
- **前端：** Streamlit
- **质量保障：** pytest + GitHub Actions

当前检索层适合个人知识库和稳定演示。后续数据量变大时，可保持 `LocalKnowledgeBase.search()` 接口不变，将实现替换为 BGE Embedding + FAISS、Milvus 或 pgvector。



## 安全说明

- `.env` 已加入 `.gitignore`，仓库仅提交 `.env.example`
- 简历属于敏感个人信息，公开演示时请使用脱敏或示例数据
- AI 模式会将当前简历与 JD 发送给配置的模型服务


## License

[MIT](LICENSE)
