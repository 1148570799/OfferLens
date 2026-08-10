# OfferLens 架构说明

## 1. 设计目标

OfferLens 需要同时满足三个目标：分析结果可解释、模型建议有依据、API 不可用时仍可演示。因此系统不让大模型直接完成所有工作，而是把稳定、可计算的步骤下沉到本地模块和工具。

## 2. 分层结构

### 交互层

`app.py` 负责文件上传、参数输入、状态展示和报告下载。它不实现分析算法，只负责组织用户工作流。

### 领域层

- `document_loader.py` 将 PDF、DOCX、TXT 和 Markdown 转换为统一文本。
- `analysis.py` 提取技能和岗位要求，并组合技能覆盖率与 TF-IDF 文本相关度。
- `knowledge_base.py` 加载 Markdown/TXT 文档，切分后建立字符 n-gram TF-IDF 索引。
- `reporting.py` 在不调用模型时生成基础报告。

### 智能体层

`tools.py` 将岗位提取、匹配计算和知识检索封装为 LangChain Tool。`agent.py` 使用 `create_agent` 创建基于 LangGraph 的调用循环，并从消息序列中收集工具轨迹。

## 3. 执行流程

```mermaid
sequenceDiagram
    actor U as 用户
    participant UI as Streamlit
    participant P as 文档解析器
    participant M as 匹配分析
    participant A as LangGraph Agent
    participant T as Tools
    participant R as RAG 索引
    participant L as DeepSeek

    U->>UI: 上传简历并粘贴 JD
    UI->>P: 解析 PDF/DOCX/TXT
    P-->>UI: 简历文本
    UI->>M: 计算技能覆盖与相关度
    M-->>UI: MatchResult
    UI->>A: 提交简历、JD 与目标岗位
    A->>L: 请求下一步决策
    L-->>A: 请求调用工具
    A->>T: 岗位分析 / 匹配计算
    T->>R: 检索求职知识
    R-->>T: 内容与来源
    T-->>A: 结构化工具结果
    A->>L: 基于证据生成报告
    L-->>UI: Markdown 报告
    UI-->>U: 分数、建议、来源、调用轨迹
```

## 4. 匹配评分

当前综合分由两部分组成：

```text
综合匹配度 = 70% × 技能覆盖率 + 30% × 文本相关度
```

技能覆盖率来自规范化技能词典，便于解释命中和缺失项；文本相关度使用字符 n-gram TF-IDF 与余弦相似度，对中英文混合岗位描述较稳定。该分数用于发现信息差，不代表录用概率。

## 5. RAG 检索

知识库启动时完成加载、分块和向量化，Streamlit 使用资源缓存避免每次交互重复构建索引。检索结果包含标题、来源文件、相关度和原文片段，既提供给 Agent，也在界面中展示。

## 6. 可靠性设计

- API Key 缺失时走本地报告，不影响解析、评分和 RAG。
- 工具返回 JSON，减少模型误读非结构化结果。
- 系统提示禁止编造经历与量化指标，未知数字统一使用占位符。
- 文档解析和确定性算法由离线测试覆盖，不依赖模型网络。
- `.env` 与代码分离，避免密钥进入版本控制。

## 7. 扩展方向

- 使用 BGE 系列嵌入模型与 FAISS/Milvus 替换 TF-IDF 检索
- 增加岗位信息抓取工具和多岗位横向比较
- 使用 LangGraph Checkpointer 保存多轮会话状态
- 引入评测数据集，统计检索 Recall@K 和建议采纳率
- 增加匿名化处理与字段级敏感信息遮蔽
