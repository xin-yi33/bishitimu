# Mini Agent — 从零手写核心循环的最小可用 AI Agent

本项目从零实现最小可用（Minimum Viable）AI Agent：**核心 Agent Runtime 循环、工具注册分发、输出解析、Session 隔离与 Memory 压缩均自行手写**，不使用 `LangGraph`、`AgentExecutor`、`OpenHands`、`OpenClaw`、`PI` 等现有 Agent 执行框架；仅借助 `langchain-openai`（`ChatOpenAI`）与 `langchain-core`（`@tool`、`SystemMessage`/`HumanMessage`/`AIMessage`/`ToolMessage`）简化底层接口调用与工具 Schema 声明，让代码结构保持极简直观。

---

## 1. 目录结构

```text
mini-agent/
├── .env.example                  # 环境变量模板（严禁将真实 API Key 提交到代码库）
├── pyproject.toml                # 项目元信息与 pytest 配置
├── requirements.txt
├── README.md
├── docs/
│   ├── AI_PROMPT_AND_NOTES.md    # /grill-me 架构访谈决策、AI Prompt 与调试排障记录
│   └── sample_handbook.md        # read_docs 工具演示用本地文档
├── mini_agent/
│   ├── config.py                 # 环境变量与 .env 安全加载、循环/压缩阈值配置
│   ├── llm.py                    # OpenAIChatBackend（ChatOpenAI 封装）+ OutputParser（思考/工具/终答提取）
│   ├── trace.py                  # 结构化 JSONL TraceLogger + 终端实时 Trace 打印
│   ├── memory.py                 # sessions.json 索引、memory.md 持久化、上下文组装与压缩
│   ├── runtime.py                # 核心 4 步手写 AgentRuntime 循环与异常处理
│   ├── cli.py                    # PyCharm 友好 CLI 交互终端（多窗口命令与 --session 参数）
│   └── tools/
│       ├── registry.py           # ToolContext / ToolRegistry 注册管理与异常隔离分发
│       └── builtins.py           # 5 个 @tool 内置工具（calculator/search/weather/todo/read_docs）
└── tests/
    ├── conftest.py               # 离线 MockLLMClient 与测试夹具
    ├── test_parser.py            # 输出解析器单测
    ├── test_tools.py             # 工具注册、安全计算、Session 隔离 todo 等单测
    ├── test_runtime_loop.py      # 4 步循环、多步工具链、自愈重试、max_steps 与异常测试
    ├── test_sessions_and_memory.py # 窗口 1/2 隔离、纯对话/带工具追问、memory 召回与压缩测试
    ├── test_trace.py             # Trace 日志落盘测试
    └── test_live_smoke.py        # 可选真 API 冒烟测试（未配置 Key 时自动跳过）
```

---

## 2. 环境配置与运行方式

### 2.1 安装依赖

```bash
pip install -r requirements.txt
```

### 2.2 配置 API Key（安全规范）

> 代码中**绝不硬编码任何 LLM API Key**。

1. 复制 `.env.example` 为 `.env`（`.env` 已在 `.gitignore` 中忽略）：
   ```bash
   cp .env.example .env
   ```
2. 在 `.env` 或系统环境变量中设置 `DEEPSEEK_API_KEY`：
   ```ini
   DEEPSEEK_API_KEY=sk-你的真实密钥
   DEEPSEEK_BASE_URL=https://api.deepseek.com
   DEEPSEEK_MODEL=deepseek-chat
   ```

### 2.3 在 PyCharm / 终端中运行

```bash
python -m mini_agent --session window-1
```

#### 演示“用户 A 打开窗口 1 与窗口 2 独立对话”的两种方式：

- **方式 A（单终端快速切换）**：
  1. 启动后默认在 `window-1`，输入：`查北京明天天气，如果需要带伞请帮我记一条待办`
  2. 输入 `/new window-2` 切换到窗口 2，输入：`帮我参考模板写周报，并加一条周五交周报的待办`
  3. 输入 `/switch window-1` 切回窗口 1，继续追问：`刚才查了什么？再加一条买折叠伞的待办`
  4. 输入 `/switch window-2` 切回窗口 2，继续追问：`把刚才的周报精简成三句话`
- **方式 B（PyCharm 双 Run 标签并行）**：
  - 终端 1 运行 `python -m mini_agent --session window-1`
  - 终端 2 运行 `python -m mini_agent --session window-2`
  - 两个进程共享 `data/sessions.json` 与各自目录的 `memory.md` / `todos.json`，互不干扰。

常用 CLI 命令：`/new [id]`、`/switch <id>`、`/sessions`、`/memory`、`/trace on|off`、`/clear`、`/help`、`/exit`。

---

## 3. 系统设计

### 3.1 核心 4 步 Agent 循环 (`mini_agent/runtime.py`)

```text
用户输入 ─▶ [Step 1] 组装上下文 (System + memory.md + 活跃历史 + 当前输入)
                │
                ▼
            [Step 2] 调用 LLM (携带 Tool Schemas) ─▶ OutputParser 解析
                │
        ┌───────┴────────┐
        │ 无 tool_calls  │ 有 tool_calls（且 step <= max_steps）
        ▼                ▼
   返回最终答案      [Step 3] ToolRegistry.execute(name, args, ToolContext)
   & 持久化记忆           │
        ▲                ▼
        └────────── [Step 4] 追加工具结果回工作上下文，进入下一步循环
                    （若达到 max_steps=6，剥离 tools 强制汇总返回）
```

### 3.2 工具注册机制与内置工具 (`mini_agent/tools/`)

- **注册机制**：使用 `@tool` 声明各工具的名称、中文描述与类型参数，`ToolRegistry` 集中注册管理并通过 `convert_to_openai_tool()` 导出标准 OpenAI Function Calling Schema 供大模型决策；执行阶段通过 `ContextVar` 注入 `ToolContext(session_id, data_dir, docs_dir)` 并做异常捕获封装。
- **5 个内置工具**：
  1. `calculator`：基于 Python `ast` 的安全数学求值器（禁止任意代码执行，支持四则运算与 `sqrt/round/abs/min/max/pow`）。
  2. `search`：本地确定性 Mock 知识库检索，返回 `title / url / snippet`。
  3. `weather`：本地 Mock 天气服务（支持中文/英文城市与 `today`/`tomorrow`）。
  4. `todo`：支持 `add / list / complete / delete`，通过 `ToolContext.session_id` 持久化到 `data/sessions/<session_id>/todos.json`，**实现工具状态的严格 Session 隔离**。
  5. `read_docs`：受限读取 `docs/` 下本地文档（带路径穿越防护）。

### 3.3 LLM 输出解析 (`mini_agent/llm.py`)

`OutputParser.parse()` 统一处理以下输出形态：
- **思考过程 (`thought`)**：提取 DeepSeek `reasoning_content` 字段或文本中的 `<thought>...</thought>` 标签，并从展示给用户的正文中剥离。
- **工具调用 (`tool_calls`)**：优先解析原生 `message.tool_calls`；若模型以纯文本返回 `<tool_call>{...}</tool_call>` 也支持兜底提取；若 JSON 参数畸形，不崩溃，而是记录 `parse_error` 并作为工具观测返回给 LLM 触发自愈重试。
- **最终答案 (`final_answer`)**：无工具调用时返回清洗后的回复文本。

### 3.4 多 Session 隔离与持久化 (`mini_agent/memory.py`)

- `data/sessions.json`：统一登记所有 `session_id`、标题、创建/更新时间、轮次计数以及对应文件路径。
- `data/sessions/<session_id>/`：每个窗口拥有完全隔离的四个文件：
  - `memory.md`：人类可读的 Markdown 长期记忆（压缩摘要、关键状态与事实、近期轮次摘要）。
  - `messages.json`：活跃滑动窗口原始消息（保留精确的 `tool_call_id` 映射，确保工具链追问不丢失协议字段）。
  - `todos.json`：该窗口专属的待办列表。
  - `trace.jsonl`：该窗口独立的执行追踪日志。

### 3.5 Context 工程：信息取舍、Memory 召回时机与放置方式、上下文压缩

1. **哪些信息塞入 Context / 哪些不塞**：
   - **塞入 Context**：System Prompt、从 `memory.md` 召回的长期记忆、活跃窗口内的 `user` 输入、`assistant(content / tool_calls)` 与 `tool` 执行结果（单条超长输出按 `max_tool_output_chars=3000` 截断）。
   - **不塞入后续历史**：Agent 的中间思考过程（`thought` / `reasoning_content`）**只写入 `trace.jsonl` 与本次 `RunResult.thoughts`**，不持久化进多轮历史上下文。这样可以避免长对话中 CoT 文本快速膨胀 Token 并干扰后续推理。
2. **Memory 的召回时机与放置方式**：
   - **召回时机**：在每一次 `AgentRuntime.run_turn()` 的 **Step 1（组装上下文阶段）**，实时读取当前 Session 的 `memory.md`（切分/切换窗口或进程重启后依然生效）。
   - **放置方式**：将 `memory.md` 中的「早期对话压缩摘要 (`Compressed History Summary`)」和「关键状态与事实 (`Session State & Key Facts`)」拼装进 `<session_memory>...</session_memory>` XML 标签块，**注入到 System Prompt 的尾部**（位于活跃对话消息列表之前）。
   - **防重复机制**：当 `messages.json` 活跃窗口非空时，不重复注入 `Recent Turn Log`，避免与活跃窗口原文重复；当冷启动或活跃窗口为空时，自动补充召回 `Recent Turn Log`。
3. **Context 过长压缩策略**：
   - 每轮结束后检测活跃窗口是否超出 `max_context_turns=10` 轮或 `max_context_chars=12000` 字符。
   - 触发压缩时，按**完整用户轮次边界**切分消息（保证 `assistant(tool_calls)` 与对应 `tool` 响应成对保留或成对淘汰，绝不破坏 OpenAI 消息协议），保留最近 `keep_recent_turns=4` 轮。
   - 将被淘汰的早期轮次调用 LLM 总结为简洁中文要点（若 LLM 调用失败则自动降级为确定性规则提取摘要），覆写更新至 `memory.md` 的 `## 1. Compressed History Summary`，同时裁剪 `messages.json`。

### 3.6 异常处理与 Trace 日志

- **异常处理**：捕获 `AuthenticationError / APITimeoutError / RateLimitError / APIConnectionError`，异常时中止当前轮写入，保证 `messages.json` 不被半成品污染；工具参数错误/未知工具/执行异常转化为结构化错误观测回传给 LLM；单轮工具循环超过 `max_steps=6` 时强制禁用工具并生成阶段性总结。
- **Trace 日志**：每个动作发射 `turn_start`、`llm_request`、`llm_response`、`tool_start`、`tool_end`、`context_compressed`、`turn_end`、`error` 事件，落盘至 `trace.jsonl` 并支持终端实时打印。

---

## 4. 运行测试

使用 `MockLLMClient` 进行全流程离线确定性测试（若环境已设置 `DEEPSEEK_API_KEY`，`test_live_smoke.py` 会自动执行真实接口冒烟测试；未设置则自动跳过）：

```bash
pytest -v
```

覆盖测试项（共 19 个用例）：
- 输出解析：原生 `tool_calls`、`reasoning_content`、`<thought>` 标签、`<tool_call>` 文本兜底、畸形 JSON 容错
- 工具体系：Schema 导出与必填校验、`calculator` 安全 AST 与代码注入拦截、`search`/`weather`/`read_docs`（含路径穿越拦截）、`todo` 跨 Session 隔离
- 运行时循环：直接回复、多步串联工具调用、参数错误自愈、最大步数保护、`LLMError` 事务回滚保护、思考过程不污染后续上下文
- 多窗口与记忆：窗口 1（查天气记待办）与窗口 2（写周报记待办）交叉切换与追问（纯对话追问 + 带工具追问）、上下文压缩与 `memory.md` 召回放置
- Trace 日志：JSONL 事件序列与终端回调验证

---

## 5. AI Prompt 与思考决策记录

完整的 `/grill-me` 需求澄清树、架构取舍理由、Prompt 设计及开发调试踩坑记录见：[docs/AI_PROMPT_AND_NOTES.md](docs/AI_PROMPT_AND_NOTES.md)。
