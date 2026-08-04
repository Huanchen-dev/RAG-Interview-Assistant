# 编程面试知识库助手：基于混合检索的RAG智能问答系统

一个面向编程面试与技术学习资料的本地知识库助手。

用户上传 TXT、Markdown、PDF、DOCX 或 PPTX 资料后，系统会构建本地向量知识库；提问时依次查询 Redis 缓存、MySQL FAQ 和 RAG。只有前两层未命中时，才通过 HyDE、BGE-M3 混合检索、RRF 融合和父块回溯获取上下文，再由 Qwen3-Max 生成回答，并通过 SSE 流式展示。

项目已完成从资料入库到问答、会话和评估的主链路：

```text
文档上传 -> 解析与切分 -> Milvus Lite 入库
用户提问 -> Redis 缓存 -> MySQL FAQ -> RAG 混合检索 -> SSE 展示
         -> 会话持久化 -> RAGAS 评估
```

## 项目特点

- **混合检索**：BGE-M3 同时生成稠密向量和稀疏向量，兼顾语义匹配与关键词匹配。
- **RRF 融合排序**：按两路检索结果的排名进行融合，避免直接比较不同尺度的原始分数。
- **父子块切分**：使用子块精准检索，命中后回溯父块，为大模型补充完整上下文。
- **HyDE 检索增强**：先生成假设回答，再使用假设回答检索知识库。
- **三层查询链路**：按 Redis 缓存、MySQL FAQ、RAG 的顺序查询，减少重复生成和模型调用。
- **依赖优雅降级**：Redis 或 MySQL 连接失败时记录告警并继续使用剩余问答链路，不阻断 API 启动。
- **Embedding 懒加载**：FastAPI 启动时不加载 BGE-M3，首次导入或检索时才加载并在后续请求中复用。
- **多会话问答**：使用 `session_id` 隔离会话，并将历史消息持久化到本地文件。
- **SSE 流式输出**：FastAPI 持续发送答案片段，Streamlit 页面逐块展示。
- **RAGAS 评估**：使用真实问答链路生成评估样本，并计算四项核心指标。
- **分层结构**：按照展示层、Controller、Service、Repository 和 Core 组织代码。

## 系统架构

```mermaid
flowchart LR
    User["用户"] --> UI["Streamlit 展示层"]
    UI --> Client["API Client"]
    Client --> API["FastAPI Controller"]

    API --> RAG["RagService"]
    API --> KB["KnowledgeBaseService"]

    RAG --> Redis["Redis Cache"]
    Redis --> FAQ["MySQL FAQ"]
    FAQ --> VectorRepo["VectorStoreRepository"]
    KB --> VectorRepo
    RAG --> HistoryRepo["FileChatMessageHistory"]

    VectorRepo --> BGE["BGE-M3"]
    VectorRepo --> Milvus[("Milvus Lite")]
    HistoryRepo --> History[("chat_history")]
    RAG --> Qwen["Qwen3-Max"]

    Eval["RAGAS Evaluation"] --> RAG
    Eval --> Qwen
```

各层职责：

| 层次 | 位置 | 主要职责 |
|---|---|---|
| 展示层 | `app.py`、`frontend/` | 页面交互、HTTP 请求、SSE 消费 |
| Controller | `api.py` | 接收请求、校验参数、返回 HTTP 或 SSE 响应 |
| Service | `backend/services/` | 编排问答、文档入库和 FAQ 业务 |
| Repository | `backend/repositories/` | 访问 Milvus、Redis 和会话文件 |
| Core | `backend/core/` | 管理配置、项目路径和日志 |
| Evaluation | `evaluation/` | 构建评估集并执行 RAGAS 指标 |

## 核心流程

### 1. 文档入库

```text
上传文件
  -> FastAPI 保存临时文件
  -> KnowledgeBaseService 解析文本
  -> 根据文本 MD5 判断是否重复
  -> 切分父块和子块
  -> BGE-M3 编码子块
  -> 父块、子块和向量写入 Milvus Lite
```

当前切分参数：

| 类型 | 块大小 | 重叠大小 | 作用 |
|---|---:|---:|---|
| 父块 | 2000 字符 | 200 字符 | 保存完整语义上下文 |
| 子块 | 200 字符 | 50 字符 | 提高检索匹配精度 |

父块只保存原文，不参与向量搜索。子块记录 `parent_id`，检索命中后再回到父块集合查询完整内容。

### 2. 智能问答

```text
用户问题
  -> Redis 缓存命中：直接返回
  -> Redis 未命中，MySQL FAQ 精确命中：直接返回并写入缓存
  -> 前两层均未命中：进入 RAG
  -> HyDE 生成假设回答
  -> BGE-M3 编码查询
  -> 稠密检索 + 稀疏检索
  -> RRF 融合子块排名
  -> 根据 parent_id 回溯父块
  -> 拼接上下文、问题和历史消息
  -> Qwen3-Max 生成答案
  -> FastAPI 包装 SSE 事件
  -> Streamlit 流式展示
```

两路检索各召回 10 个子块，RRF 的默认参数为 `k=60`：

```text
RRF score = 1 / (k + rank)
```

融合后默认选择排名最靠前的 3 个子块，再按首次命中顺序去重并回溯父块，因此最终返回的父块数量最多为 3 个。

Redis 和 MySQL FAQ 由环境变量控制是否启用。启用后若连接失败，系统会自动跳过故障依赖并继续使用后续链路；这属于应用级优雅降级，不等于数据库服务本身会由 Python 自动安装或启动。

### 3. 会话管理

- 前端使用 UUID 生成 32 位十六进制 `session_id`。
- `RunnableWithMessageHistory` 根据 `session_id` 读取和追加历史消息。
- 每个会话单独保存到 `chat_history/`。
- 新建会话只生成新的 ID，不会删除已有历史。
- 历史会话接口支持列出会话摘要和恢复完整消息。
- Redis 缓存键包含 `session_id`，避免不同会话错误复用回答。

## 技术栈

| 类型 | 技术 |
|---|---|
| 大模型 | 阿里云百炼 Qwen3-Max |
| Embedding | BGE-M3 |
| RAG 编排 | LangChain LCEL |
| 向量数据库 | Milvus Lite |
| 后端服务 | FastAPI |
| 流式协议 | SSE |
| 前端展示 | Streamlit |
| 评估框架 | RAGAS |
| 文档解析 | PyMuPDF、python-docx、python-pptx |
| 查询加速与直答 | Redis 缓存、MySQL FAQ |

## 项目结构

```text
.
├── app.py                              # Streamlit 启动入口
├── api.py                              # FastAPI 启动入口与 Controller
├── requirements.txt                    # Python 依赖
├── frontend/
│   ├── api_client.py                   # HTTP 请求与 SSE 事件解析
│   └── pages/
│       ├── qa.py                       # 智能问答页面
│       └── upload.py                   # 知识库页面
├── backend/
│   ├── core/
│   │   ├── config.py                   # 模型、切分、数据库与路径配置
│   │   └── logger.py                   # 日志配置
│   ├── services/
│   │   ├── rag_service.py              # 检索、问答与流式生成
│   │   ├── knowledge_base_service.py   # 文档解析、切分、去重与入库
│   │   └── faq_service.py              # MySQL FAQ 精确匹配
│   └── repositories/
│       ├── vector_store.py             # BGE-M3、Milvus 与混合检索
│       ├── chat_history.py             # 会话历史持久化
│       └── redis_cache.py              # Redis 会话级问答缓存
├── evaluation/
│   ├── build_dataset.py                # 构建 RAGAS 四字段评估集
│   ├── run_evaluation.py               # 执行四项评估指标
│   ├── data/                           # 人工题库与生成的评估样本
│   └── results/                        # CSV、JSON 评估结果
└── docs/
    └── images/                         # README 人工验收截图
```

以下目录属于本地运行数据，默认不提交到仓库：

```text
data/
chat_history/
logs/
milvus_data.db/
evaluation/data/
evaluation/results/
docs/superpowers/
docs/testing/
```

## 快速启动

当前版本已在 Windows、PowerShell 和 Python 3.14 环境完成验证。AI 相关依赖对 Python 版本较敏感，建议使用 `requirements.txt` 中固定的版本。

### 1. 获取项目

```powershell
git clone https://github.com/Huanchen-dev/RAG-Interview-Assistant.git
cd RAG-Interview-Assistant
```

### 2. 创建虚拟环境并安装依赖

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

安装依赖后可以先启动 FastAPI。BGE-M3 使用懒加载：FastAPI 启动时不会加载模型，第一次导入资料或发起 RAG 检索时，ModelScope 才会下载并加载模型，因此首次使用向量能力会明显慢于后续请求。

### 3. 创建本机 `.env` 配置

在项目根目录新建 `.env`。它相当于“本机私有配置文件”：保存不同电脑、不同环境下会变化的连接参数，而 `backend/core/config.py` 负责读取并转换这些配置。真实 `.env` 已被 `.gitignore` 忽略，不能提交到 GitHub。

```dotenv
DASHSCOPE_API_KEY="你的 API Key"

RAG_ENABLE_FAQ=true
RAG_MYSQL_HOST=localhost
RAG_MYSQL_USER=root
RAG_MYSQL_PASSWORD="你的 MySQL 密码"
RAG_MYSQL_DATABASE=rag_faq

RAG_ENABLE_REDIS_CACHE=true
RAG_REDIS_HOST=localhost
RAG_REDIS_PORT=6379
RAG_REDIS_DB=0
```

该 Key 同时用于：

- HyDE 假设回答生成。
- 最终 RAG 回答生成。
- RAGAS 评估模型打分。

如果只想运行基础 RAG，可把两个开关设为 `false`，此时不需要 MySQL 和 Redis。

### 4. 准备 MySQL 与 Redis

完整三层链路需要本机预先安装 MySQL 和 Redis。Windows 可使用 Memurai 作为 Redis 兼容服务，并在“服务”管理器中把 MySQL、Memurai 的启动类型设为“自动”。这样开机后由 Windows 启动它们，不需要每次通过 Codex、PyCharm 或命令行手动打开。

首次使用 MySQL 时创建数据库：

```sql
CREATE DATABASE rag_faq
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;
```

项目成功连接后会通过 `CREATE TABLE IF NOT EXISTS` 自动创建 `faq` 表。应用不会自动安装或启动 MySQL/Memurai；若服务没有启动，Redis 会降级为无缓存模式，FAQ 会降级到 RAG，FastAPI 仍可继续工作。

### 5. 启动 FastAPI

```powershell
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

服务地址：

- 健康检查：`http://127.0.0.1:8000/health`
- Swagger 文档：`http://127.0.0.1:8000/docs`

FastAPI 在启动阶段只初始化一次 `RagService` 和 `KnowledgeBaseService`。BGE-M3 在首次使用时通过加锁完成一次加载，向量编码也通过锁避免并发占用过多内存，后续请求复用同一个模型实例。

### 6. 启动 Streamlit

打开第二个 PowerShell 终端：

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py
```

访问 `http://127.0.0.1:8501`，先在“知识库管理”页面导入资料，再进入“智能问答”页面提问。

## API

| 方法 | 路径 | 作用 |
|---|---|---|
| `GET` | `/health` | 检查 API 服务状态 |
| `POST` | `/knowledge/files` | 上传并导入知识库文件 |
| `GET` | `/knowledge/stats` | 查询父块与子块数量 |
| `GET` | `/chat/sessions` | 获取历史会话列表 |
| `GET` | `/chat/sessions/{session_id}` | 恢复指定会话 |
| `POST` | `/qa/stream` | SSE 流式问答 |

问答请求体：

```json
{
  "question": "什么是父子块切分？",
  "session_id": "0123456789abcdef0123456789abcdef"
}
```

`session_id` 必须是 32 位小写十六进制字符串。Streamlit 前端会自动生成，普通用户不需要手动填写。

SSE 接口可能返回三类事件：

| 事件 | 含义 |
|---|---|
| `message` | 一段答案内容及其来源通道 |
| `done` | 本次生成正常结束 |
| `error` | 流式处理过程中出现异常 |

## RAGAS 评估

### 1. 准备人工题库

在 `evaluation/data/eval_questions.json` 中维护问题和参考答案：

```json
[
  {
    "user_input": "为什么父子块检索通常比只检索大块或只检索小块更合适？",
    "reference": "大块能保留完整语义但定位不够精准，小块检索更精准但可能缺少上下文。父子块方案检索子块，命中后通过 parent_id 返回对应父块。"
  }
]
```

评估题库属于本地数据。如果克隆后的项目中没有 `evaluation/data/`，按以上结构创建即可。

本轮验收使用 5 道来自个人 Obsidian 技术笔记的知识点问题：

| 题号 | 实际问题 | 检查目标 |
|---|---|---|
| Q1 | 为什么父子块检索通常比只检索大块或只检索小块更合适？ | 父子块召回与完整上下文 |
| Q2 | 在知识问答系统中，Redis缓存、FAQ和RAG分别适合处理什么问题，为什么通常按这个顺序查询？ | 三层问答职责与工程取舍 |
| Q3 | 怎样判断一个大模型问答接口是真流式输出，而不是把完整答案生成后再切片展示？ | SSE端到端流式机制 |
| Q4 | RAGAS中的Faithfulness、Context Precision和Context Recall分别衡量什么？ | RAGAS指标理解 |
| Q5 | 使用MD5进行文档去重时，为什么应在向量数据库写入成功后再保存MD5？这种去重方式有什么边界？ | 导入一致性与文件级去重边界 |

### 2. 生成四字段评估集

Milvus Lite 本地数据库同一时间只能由一个进程持有。运行评估前先停止 FastAPI，释放 `milvus_data.db` 的文件锁，避免出现 `DataDirLockedError`。

```powershell
python -m evaluation.build_dataset
```

脚本会真实调用项目的 RAG 链路，并生成：

```text
evaluation/data/ragas_eval_dataset.json
```

每条样本包含：

| 字段 | 来源 | 作用 |
|---|---|---|
| `user_input` | 人工题库 | 用户问题 |
| `reference` | 人工题库 | 参考答案 |
| `response` | RAG 实际运行 | 大模型生成的回答 |
| `retrieved_contexts` | RAG 实际运行 | 本次检索到的父块上下文 |

### 3. 执行评估

```powershell
python -m evaluation.run_evaluation
```

当前评估指标：

| 指标 | 主要判断 |
|---|---|
| Faithfulness | 回答是否忠于检索上下文 |
| Context Precision | 检索结果中相关内容是否排在前面 |
| Context Recall | 参考答案需要的信息是否被检索完整 |
| Answer Correctness | 实际回答与参考答案是否一致 |

评估脚本通过 `LangchainLLMWrapper` 将 Qwen3-Max 绑定为 RAGAS 的评估模型，并逐条处理 `SingleTurnSample`。

当前 `AnswerCorrectness` 使用 `weights=[1.0, 0.0]`，只保留基于评估大模型的事实正确性判断，不启用需要额外 Embedding 的语义相似度分量。

结果输出到：

```text
evaluation/results/ragas_eval_result.csv
evaluation/results/ragas_eval_result.json
```

### 4. 本次五题评估结果

本轮使用真实 RAG 链路生成 `response` 与 `retrieved_contexts`，再由 Qwen3-Max 逐项评分：

| 题号 | Faithfulness | Context Precision | Context Recall | Answer Correctness |
|---|---:|---:|---:|---:|
| Q1 | 0.8000 | 1.0000 | 1.0000 | 0.6047 |
| Q2 | 0.9000 | 1.0000 | 1.0000 | 0.7273 |
| Q3 | 0.9091 | 1.0000 | 1.0000 | 0.8837 |
| Q4 | 1.0000 | 1.0000 | 1.0000 | 0.7000 |
| Q5 | 0.9412 | 1.0000 | 1.0000 | 0.5385 |
| **平均值** | **0.9101** | **1.0000** | **1.0000** | **0.6908** |

5 道题的 Context Precision 与 Context Recall 均为 1.0，说明本批样本需要的证据已被完整召回且相关内容排在前面。Q5 的 Answer Correctness 最低；人工对照后确认系统回答覆盖了参考答案中的MD5保存顺序、错误跳过风险、字节级去重和语义去重边界，但系统额外补充了故障示例与细粒度去重方案，因此该分数更多反映答案展开程度与参考答案口径差异，不能直接判定为检索失败。

![五题RAGAS评估结果](docs/images/ragas-five-question-results.png)

评估完成后可以重新启动 FastAPI，恢复页面问答服务。

## 人工验收演示

### RAG混合检索与来源展示

知识点问题通过稠密、稀疏双路检索与RRF融合得到回答，页面明确显示来源为 `RAG`。

![RAG混合检索问答](docs/images/rag-hybrid-retrieval.png)

### 同一会话上下文追问

第二轮使用“它们”承接上一轮的稠密检索与稀疏检索，系统结合会话历史解释原始分数为何不能直接相加，并给出RRF融合方式。

![RAG上下文追问](docs/images/rag-history-follow-up.png)

### FAQ与Redis缓存命中

标准问题首次由MySQL FAQ返回；同一会话原样再次提问后命中Redis缓存，页面分别展示两种来源。

![FAQ与Redis三层路由](docs/images/faq-redis-routing.png)

## 已完成验证

当前完成的是本机功能验收和小样本评估，不等同于生产压测：

- TXT、Markdown、PDF、DOCX、PPTX 五种格式均已成功导入。
- 本轮验收资料来自个人 Obsidian 技术笔记，5 个文件共生成 6 个父块、61 个子块；重复文件可被 MD5 正确拦截。
- Redis 命中、FAQ 精确命中、RAG 回退三种回答来源均已在页面手动验证。
- Redis 连接异常时可降级到 FAQ/RAG；MySQL 连接异常时可降级到 RAG，API 健康检查保持正常。
- 5 条 RAGAS 样本的平均分为 Faithfulness 0.9101、Context Precision 1.0000、Context Recall 1.0000、Answer Correctness 0.6908。结果证明本批小样本的检索表现稳定，生成评分仍会受到参考答案完整度和回答展开程度影响。

## 环境变量

项目启动时会自动读取根目录 `.env`。如果同名配置同时存在于操作系统环境变量和 `.env` 中，操作系统环境变量优先，便于部署环境覆盖本机配置。

### 必需配置

| 环境变量 | 说明 |
|---|---|
| `DASHSCOPE_API_KEY` | 阿里云百炼 API Key |

### 前端配置

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `RAG_API_BASE_URL` | `http://127.0.0.1:8000` | Streamlit 调用的 FastAPI 地址 |

### MySQL FAQ

| 环境变量 | 默认值 |
|---|---|
| `RAG_ENABLE_FAQ` | `false` |
| `RAG_MYSQL_HOST` | `localhost` |
| `RAG_MYSQL_USER` | `root` |
| `RAG_MYSQL_PASSWORD` | 空字符串 |
| `RAG_MYSQL_DATABASE` | `rag_faq` |

当前 FAQ 使用 MySQL 精确问题匹配。连接失败时自动降级为仅使用 RAG，不阻断主问答链路。

### Redis 缓存

| 环境变量 | 默认值 |
|---|---|
| `RAG_ENABLE_REDIS_CACHE` | `false` |
| `RAG_REDIS_HOST` | `localhost` |
| `RAG_REDIS_PORT` | `6379` |
| `RAG_REDIS_DB` | `0` |

Redis 连接失败时自动降级为无缓存模式。

## 关键设计取舍

- **为什么使用父子块**：子块提高检索精度，父块补充大模型需要的完整上下文。
- **为什么使用稠密与稀疏双路检索**：稠密向量擅长语义匹配，稀疏向量擅长关键词和专有名词匹配。
- **为什么使用 RRF**：两路检索分数不在同一尺度，使用排名融合比直接相加更稳定。
- **为什么前后端分离**：Streamlit 专注交互展示，FastAPI 统一承载模型、检索、知识库和会话能力。
- **为什么服务只初始化一次**：BGE-M3 加载成本较高，复用服务实例可以显著降低请求开销。
- **为什么还要懒加载 BGE-M3**：服务实例可以先建立 Milvus、FAQ 和缓存连接，只有真正使用向量能力时才占用模型内存，降低启动阶段直接崩溃的风险。
- **为什么查询顺序是 Redis → FAQ → RAG**：缓存成本最低；FAQ 能快速回答固定高频问题；RAG 能处理更开放的问题但需要检索和模型生成，成本最高。
- **为什么评估绕过 FAQ 和缓存**：RAGAS 需要单独观察 RAG 的检索和生成质量，不能被其他回答通道干扰。

## 当前边界

这是一个用于技术学习、项目展示和本地验证的版本，当前不将以下能力描述为已经完成：

- 生产环境部署、高并发压测和服务监控。
- 用户登录、权限控制和多租户隔离。
- Docker 或云服务器部署。
- MySQL FAQ 与 Redis 的生产级高可用、故障恢复和压力测试。
- 大规模评估集和自动化参数调优。

MySQL FAQ 与 Redis 已完成本机正常链路和故障降级验证，但仍通过环境变量控制是否启用，以便没有这两项依赖的电脑只运行基础 RAG。

当前 LangChain 会对 `RunnableWithMessageHistory` 输出弃用警告，但不影响现有会话功能。后续可在 LangGraph 项目中迁移到 Checkpointer 或 Memory。
