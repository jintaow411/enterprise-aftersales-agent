# 企业级 B2B 售后履约与合规协同 Agent（完整工程版）

基于 **DeepSeek OpenAI 兼容 API + LangGraph + 父子混合检索（BM25 + FAISS + RRF + Cross-Encoder）+ SQLite + FastAPI SSE + Ragas/pytest** 构建的零配置纯 Python 完整项目，已针对 Windows/Linux 双平台验证通过（含 `pytest.ini` 路径配置与 Windows SQLite 连接自动关闭）。

## 目录结构

```text
enterprise_agent/
├── app/
│   ├── config.py                  # 集中配置（自动加载 .env）
│   ├── schemas/models.py          # Pydantic 强校验模型（订单/退款/API/评测）
│   ├── mock_db/                   # SQLite 模拟 ERP/物流/工单库与读写工具（含 504 与注入样本）
│   ├── rag/                       # 父子文档切分 + 元数据生效过滤 + BM25/FAISS/RRF + 重排拒答
│   ├── agent/                     # 双层实体记忆、安全守卫、LangGraph 五阶段状态机
│   └── api/main.py                # FastAPI 同步 / SSE 流式 / HITL 审批接口
├── data/
│   ├── knowledge_base/            # 4 份售后 SOP（含 2024 已废止冲突版本）
│   └── eval/golden_dataset_seed.jsonl  # 16 条四层分层种子评测集
├── eval/
│   ├── run_eval.py                # V1/V2/V3 消融实验 + BFCL 工具合规 + τ-bench pass^k + 可选 Ragas
│   └── expand_dataset.py          # 调用 DeepSeek 自动扩充至 200 条分层 Golden Dataset
└── tests/                         # 覆盖全部 4 个阶段的自动化测试套件
```

## 1. 环境初始化（Windows / macOS / Linux 通用）

```bash
# 创建并激活虚拟环境
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

# 安装依赖
pip install -r requirements.txt

# 复制配置模板到 .env，并在 .env 中填入你的真实 DEEPSEEK_API_KEY
copy .env.example .env   # macOS/Linux 用 cp .env.example .env

# 初始化 Mock SQLite 数据库
python -m app.mock_db.init_db
```

## 2. 一键运行全量单元测试

项目根目录已内置 `pytest.ini`，直接运行即可：

```bash
pytest
```

## 3. 启动 FastAPI + SSE 流式服务

```bash
uvicorn app.api.main:app --reload --port 8000
```

打开浏览器访问 `http://127.0.0.1:8000/docs` 即可在线调试：
- `POST /v1/chat`：同步问答与完整工具调用 Trace
- `POST /v1/chat/stream`：SSE 流式推送节点进度、工具调用、HITL 中断与回答内容
- `POST /v1/hitl/approve`：主管审批/驳回挂起的退款草稿

## 4. 跑出真实的 V1 / V2 / V3 消融评测指标

```bash
# （可选）调用 DeepSeek 将种子评测集自动扩充校验至 200 条分层样本
python -m eval.expand_dataset --target 200

# 1) 零 Token 离线消融对比（验证架构、检索过滤、工具合规、边界防御与 pass^3）
python -m eval.run_eval --dataset data/eval/golden_dataset_seed.jsonl --trials 3

# 2) 接入真实 DeepSeek API + 本地 BGE 模型 + Ragas Faithfulness 评测
python -m eval.run_eval --dataset data/eval/golden_dataset_seed.jsonl --live-llm --use-ragas --trials 3
```

运行完成后自动在 `eval/reports/` 下生成 `ablation_report.md` 与 `ablation_report.json`，可直接作为简历与面试的真实消融数据支撑。
