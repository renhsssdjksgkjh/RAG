# Shopkeeper Brain

基于 **LangGraph** 的商品知识库问答系统：把 PDF / Markdown 产品资料解析、切分、向量化后写入 Milvus，再通过「混合检索 + 重排序 + 联网搜索」完成 RAG 问答，并提供网页端导入与对话界面。

## 功能特性

- **文档导入**：支持 PDF / Markdown，使用 MinerU 将 PDF 转为结构化 Markdown，并用视觉模型理解文档中的图片。
- **商品名识别**：LLM 结合向量检索，从文档中识别商品名，并建立独立的商品名索引。
- **混合检索**：BGE-M3 生成稠密 + 稀疏向量，在 Milvus 中做混合检索；同时支持 HyDE 改写检索。
- **多路融合**：RRF 融合本地检索与百炼 MCP 联网搜索结果。
- **精排与截断**：BGE Reranker 对候选文档重排序，并按分数断层动态截断。
- **流式问答**：基于 SSE 的流式回答，会话历史保存在 MongoDB。
- **开箱页面**：自带 `import.html`（导入）和 `chat.html`（对话）两个前端页面。

## 技术栈

| 分类 | 选型 |
| --- | --- |
| 编排 | LangGraph / LangChain |
| Web | FastAPI + Uvicorn |
| 向量库 | Milvus 2.5+ |
| 对象存储 | MinIO |
| 文档数据库 | MongoDB |
| PDF 解析 | MinerU |
| 嵌入 / 重排 | BGE-M3、bge-reranker-large（本地推理） |
| 大模型 | 阿里云百炼 DashScope（Qwen 系列，OpenAI 兼容接口） |
| 链路追踪 | LangSmith（可选） |

## 工作流程

**导入流程**

```
上传 PDF / MD
  └─ entry            识别文件类型
  └─ pdf_to_md        MinerU 解析 PDF → Markdown
  └─ md_img           视觉模型生成图片描述并替换图片引用
  └─ document_split   按标题与长度切分
  └─ item_name_rec    识别文档对应商品名
  └─ bge_embedding    生成 BGE-M3 稠密 / 稀疏向量
  └─ import_milvus    写入 Milvus（集合不存在时自动创建）
```

**查询流程**

```
用户问题
  └─ item_name_confirm  商品名确认（必要时向用户澄清）
  └─ 并行检索           向量检索 / HyDE / MCP 联网搜索
  └─ rrf                多路结果融合
  └─ rerank             BGE Reranker 精排 + 断崖截断
  └─ answer_output      生成答案（支持 SSE 流式输出）
```

## 目录结构

```
shopkeeper_brain/
├── knowledge/
│   ├── api/                    # FastAPI 入口
│   │   ├── import_router.py    # 导入服务，端口 8000
│   │   └── query_router.py     # 查询服务，端口 8001
│   ├── core/                   # 依赖注入、路径配置
│   ├── front/                  # import.html / chat.html 及静态资源
│   ├── processor/
│   │   ├── import_process/     # 导入流程（LangGraph）
│   │   └── query_process/      # 查询流程（LangGraph）
│   ├── prompt/                 # 提示词
│   ├── schema/                 # Pydantic 请求 / 响应模型
│   ├── services/               # 业务服务
│   ├── test/                   # 连接测试与学习用例
│   ├── utils/                  # Milvus / MinIO / Mongo / 模型客户端
│   ├── .env.example            # 环境变量模板
│   └── requirements.txt
├── .gitignore
└── README.md
```

## 环境要求

- **Python 3.10+**（开发环境为 3.10）
- **Docker**（推荐，用于启动 Milvus / MinIO / MongoDB）
- **阿里云百炼 API Key**（[控制台](https://bailian.console.aliyun.com/)）
- 磁盘空间建议预留 **10 GB 以上**（虚拟环境、BGE 与 MinerU 模型）
- 可选：NVIDIA GPU。默认按 CPU 推理配置，有 GPU 可显著加速。

## 快速开始

### 1. 克隆并创建虚拟环境

```bash
git clone <你的仓库地址>
cd shopkeeper_brain

python -m venv knowledge/.venv

# Windows
knowledge\.venv\Scripts\activate
# Linux / macOS
source knowledge/.venv/bin/activate
```

### 2. 安装依赖

> 注意安装顺序：`mineru` 依赖 PyTorch，从镜像源安装时可能覆盖 GPU 版 PyTorch。
> 所以先装 `requirements.txt`，再单独安装与你的环境匹配的 PyTorch。

```bash
# 基础依赖
pip install -r knowledge/requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 重新安装 PyTorch
# GPU（CUDA 12.8，按自己的 CUDA 版本调整）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
# 仅 CPU
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

源码中直接使用、但未写入 `requirements.txt` 的依赖，请补装：

```bash
pip install fastapi uvicorn python-multipart python-dotenv FlagEmbedding \
  beautifulsoup4 opencv-python html2image langchain-text-splitters \
  sseclient requests sympy modelscope
```

### 3. 启动依赖服务

如果已有可用的 Milvus / MinIO / MongoDB，跳过本节，直接在 `.env` 中填入地址即可。

在项目根目录新建 `docker-compose.infra.yml`：

```yaml
services:
  etcd:
    image: quay.io/coreos/etcd:v3.5.18
    environment:
      - ETCD_AUTO_COMPACTION_MODE=revision
      - ETCD_AUTO_COMPACTION_RETENTION=1000
      - ETCD_QUOTA_BACKEND_BYTES=4294967296
      - ETCD_SNAPSHOT_COUNT=50000
    volumes:
      - ./volumes/etcd:/etcd
    command: etcd -advertise-client-urls=http://etcd:2379 -listen-client-urls http://0.0.0.0:2379 --data-dir /etcd
    healthcheck:
      test: ["CMD", "etcdctl", "endpoint", "health"]
      interval: 30s
      timeout: 20s
      retries: 3

  minio:
    image: minio/minio:RELEASE.2024-05-28T17-19-04Z
    environment:
      MINIO_ACCESS_KEY: minioadmin
      MINIO_SECRET_KEY: minioadmin
    ports:
      - "9000:9000"
      - "9001:9001"
    volumes:
      - ./volumes/minio:/minio_data
    command: minio server /minio_data --console-address ":9001"
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:9000/minio/health/live"]
      interval: 30s
      timeout: 20s
      retries: 3

  milvus:
    image: milvusdb/milvus:v2.5.4
    command: ["milvus", "run", "standalone"]
    security_opt:
      - seccomp:unconfined
    environment:
      ETCD_ENDPOINTS: etcd:2379
      MINIO_ADDRESS: minio:9000
    ports:
      - "19530:19530"
      - "9091:9091"
    volumes:
      - ./volumes/milvus:/var/lib/milvus
    depends_on:
      - etcd
      - minio

  mongodb:
    image: mongo:7
    ports:
      - "27017:27017"
    volumes:
      - ./volumes/mongo:/data/db
```

启动：

```bash
docker compose -f docker-compose.infra.yml up -d
docker compose -f docker-compose.infra.yml ps
```

服务与默认端口：

| 服务 | 地址 | 用途 |
| --- | --- | --- |
| Milvus | `http://127.0.0.1:19530` | 向量与商品名索引 |
| MinIO API | `127.0.0.1:9000` | 原始文件与文档图片 |
| MinIO 控制台 | `http://127.0.0.1:9001` | 管理界面（minioadmin / minioadmin） |
| MongoDB | `mongodb://127.0.0.1:27017` | 会话历史 |

首次导入文档时，代码会自动创建 Milvus 集合（`kb_chunks_v1`、`kb_item_names_v1`）和 MinIO 存储桶。

### 4. 下载本地模型

需要两个 BGE 模型：嵌入模型 `BAAI/bge-m3` 和重排模型 `BAAI/bge-reranker-large`。

```bash
python -c "from modelscope import snapshot_download; print(snapshot_download('BAAI/bge-m3', cache_dir='D:/ai_models/modelscope_cache'))"
python -c "from modelscope import snapshot_download; print(snapshot_download('BAAI/bge-reranker-large', cache_dir='D:/ai_models/modelscope_cache'))"
```

命令会输出模型在本机的绝对路径，把它分别填到 `.env` 的 `BGE_M3_PATH` 和 `BGE_RERANKER_LARGE`。Linux / macOS 请把 `D:/ai_models/...` 换成自己的目录。

### 5. 配置环境变量

```bash
# Windows
copy knowledge\.env.example knowledge\.env
# Linux / macOS
cp knowledge/.env.example knowledge/.env
```

然后编辑 `knowledge/.env`，至少确认以下几项：

| 变量 | 说明 |
| --- | --- |
| `DASHSCOPE_API_KEY` | 百炼 API Key，必填 |
| `OPENAI_API_BASE` | 默认使用 DashScope OpenAI 兼容地址，一般不用改 |
| `LLM_DEFAULT_MODEL` / `ITEM_MODEL` / `VL_MODEL` | 文本、商品名、视觉模型名称 |
| `BGE_M3_PATH` | BGE-M3 模型绝对路径 |
| `BGE_RERANKER_LARGE` | bge-reranker-large 模型绝对路径 |
| `BGE_DEVICE` / `BGE_RERANKER_DEVICE` | `cpu` 或 `cuda:0` |
| `MILVUS_URL` | Milvus 地址，默认 `http://127.0.0.1:19530` |
| `MONGO_URL` / `MONGO_DB_NAME` | MongoDB 连接与会话库名 |
| `MINIO_ENDPOINT` / `MINIO_ACCESS_KEY` / `MINIO_SECRET_KEY` | MinIO 连接信息 |
| `MINIO_BUCKET_NAME` | 存储桶名，不存在会自动创建 |
| `MINERU_EXECUTABLE` | MinerU 可执行文件绝对路径（见下） |
| `MODELSCOPE_OFFLINE` | 首次下载 MinerU 模型时设为 `0`，之后可改 `1` |
| `MCP_DASHSCOPE_BASE_URL` | 百炼联网搜索 MCP 地址 |

`MINERU_EXECUTABLE` 指向虚拟环境中的可执行文件：

```text
Windows:     <项目根目录>/knowledge/.venv/Scripts/mineru.exe
Linux/macOS: <项目根目录>/knowledge/.venv/bin/mineru
```

> 首次导入 PDF 时 MinerU 会自动下载所需模型，请保证网络畅通。如果你修改了 MinerU 的模型目录，确保 `MINERU_EXECUTABLE` 仍然指向正确位置。

### 6. 启动服务

两个服务需要分别启动，且**都必须在项目根目录执行**（代码以 `knowledge.xxx` 包路径导入）：

```bash
# 终端 1：导入服务（8000）
python -m knowledge.api.import_router

# 终端 2：查询服务（8001）
python -m knowledge.api.query_router
```

如果未激活虚拟环境，可直接使用解释器：

```bash
# Windows
knowledge\.venv\Scripts\python.exe -m knowledge.api.import_router
knowledge\.venv\Scripts\python.exe -m knowledge.api.query_router

# Linux / macOS
knowledge/.venv/bin/python -m knowledge.api.import_router
knowledge/.venv/bin/python -m knowledge.api.query_router
```

访问页面：

- 导入页面：<http://localhost:8000/import.html>
- 对话页面：<http://localhost:8001/chat.html>
- 接口文档：<http://localhost:8000/docs>、<http://localhost:8001/docs>

> 建议先通过导入页面导入至少一份 PDF / Markdown，再开始问答；知识库为空时检索结果会为空。

## API 一览

**导入服务（8000）**

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/import.html` | 导入页面 |
| POST | `/upload` | 上传文件，返回 `task_id` |
| GET | `/status/{task_id}` | 查询导入进度与各节点耗时 |

**查询服务（8001）**

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/chat.html` | 对话页面 |
| POST | `/query` | 发起问答，支持流式 / 非流式 |
| GET | `/stream/{task_id}` | SSE 流式获取回答 |
| GET | `/history/{session_id}` | 获取会话历史 |
| DELETE | `/history/{session_id}` | 清空会话历史 |

请求示例：

```bash
# 上传文档
curl -X POST http://localhost:8000/upload -F "file=@产品手册.pdf"

# 查询
curl -X POST http://localhost:8001/query \
  -H "Content-Type: application/json" \
  -d '{"query":"如何测量电阻？","session_id":null,"is_stream":false}'
```

## 安装自检

启动服务前可以先测试依赖服务是否连通：

```bash
python knowledge/test/import_process/02_test_connections.py
```

该脚本会读取 `knowledge/.env`，依次测试 Milvus、MongoDB、MinIO 和大模型接口。

## 常见问题

**1. `ModuleNotFoundError: No module named 'knowledge'`**

没有在项目根目录启动。请 `cd shopkeeper_brain` 后再执行 `python -m knowledge.api.xxx`。

**2. 启动时报「缺少必须的环境变量: XXX」**

`knowledge/.env` 不存在或缺少对应项。请从 `knowledge/.env.example` 复制，并确认变量名一致。

**3. MinerU 执行失败 / 找不到命令**

检查 `MINERU_EXECUTABLE` 是否指向虚拟环境里的真实可执行文件；Linux / macOS 下路径应为 `.venv/bin/mineru`。也可以先手动执行一次 `mineru --help` 验证安装。

**4. 首次导入卡在 PDF 转 Markdown**

MinerU 正在下载模型。保持 `MODELSCOPE_OFFLINE=0` 并确认网络可达 ModelScope；下载完成后可改为 `1` 加快后续启动。

**5. GPU 没有生效**

确认安装的是 GPU 版 PyTorch（`python -c "import torch; print(torch.cuda.is_available())"` 应为 `True`），并把 `BGE_DEVICE`、`BGE_RERANKER_DEVICE` 改为 `cuda:0`。若显存不足，保持 `cpu` 并设置 `*_FP16=0`。

**6. 回答里的图片无法显示（403 / 404）**

- `MINIO_ENDPOINT` 必须是浏览器能访问的地址，不能只写容器内部主机名。
- MinIO 存储桶默认是私有的。请在 MinIO 控制台（`:9001`）把 `knowledge-base-files` 桶的访问策略设为 public read，否则浏览器无法直接加载图片。

**7. 端口被占用**

两个服务的端口写在 `knowledge/api/import_router.py` 和 `query_router.py` 末尾的 `uvicorn.run(...)` 中（8000 / 8001），可按需修改；同时需要同步修改前端页面里的接口地址（`knowledge/front/import.html`、`chat.html` 中的 `API_BASE`）。

**8. 服务启动后局域网其他机器访问不到**

两个服务都绑定了 `localhost`。如需局域网访问，把 `host="localhost"` 改为 `host="0.0.0.0"`，并注意前端页面里的 `API_BASE` 也需要从 `127.0.0.1` 改成服务端的实际 IP。

## 安全提示

- `knowledge/.env` 包含 API Key、MinIO / MongoDB 凭据，已被 `.gitignore` 忽略，**不要提交到仓库**。
- 提交前可用 `git status` 确认 `.env` 不在待提交列表中。
- 生产环境请为 MongoDB、MinIO 设置强密码，并限制 Milvus / MinIO 端口的公网访问。
