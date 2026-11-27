# AI 辅助开发记录：需求访谈（/grill-me）与我的解题思路

本文档以“**AI 提出关键问题/备选方案 → 我如何分析取舍并拍板解决**”为主线，记录从零构建最小可用 `Mini Agent` 的完整思考过程与工程调试复盘。

---

## 一、需求拆解：AI 提出的问题与我的决策路径

在写第一行代码前，我使用 `/grill-me` 让 AI 助手沿着架构决策树逐一提问，由我结合题目约束与工程可维护性做出最终决策：

### 1. 技术栈与模型接入方式（含原生代码可读性重构）
- **AI 提出的问题**：
  > 1) 选择什么语言与接口接入大模型？2) 后期我提出“原生 Python 封装偏复杂不好读，想换 LangChain”时，AI 提醒了题目“禁止依赖现有 Agent 框架（LangGraph/OpenHands/OpenClaw/PI）、核心 Runtime 必须自行实现”的红线，并给出三种方案供我权衡。
- **我的分析与解决方案**：
  - 最初先用纯 `openai` SDK 跑通了核心循环，但手写 JSON Schema 与响应字典解析代码偏繁琐。
  - 在 AI 提示框架红线后，我拍板采用**折中方案**：**仅引入 `langchain-openai`（`ChatOpenAI`）和 `langchain-core`（`@tool` 与标准消息对象）来简化模型调用与参数 Schema 声明，严格禁用 `AgentExecutor` 与 `LangGraph`**。
  - 密钥全部通过 `os.environ.get("DEEPSEEK_API_KEY")` / `.env` 注入，杜绝硬编码泄漏。

### 2. 交互形态与多窗口演示方式
- **AI 提出的问题**：
  > “窗口 1 查天气记待办 / 窗口 2 写周报记待办”希望以哪种形态呈现：FastAPI + Web 前端、HTTP API 还是 CLI 终端？
- **我的分析与解决方案**：
  - 既然题目核心考察 Agent Runtime、Session 隔离与 Context 管理而非前端页面，我选择实现为 **PyCharm 中的 CLI 应用**。
  - 为了在 CLI 中真实还原“多窗口独立对话”，我要求同时支持两种方式：**单终端命令切换**（`/new`、`/switch <id>`、`/sessions`）和**PyCharm 多 Run 标签并行**（`--session window-1` / `--session window-2`），底层共享同一套磁盘持久化目录。

### 3. 工具 Schema 决策与输出解析机制
- **AI 提出的问题**：
  > 工具调用是采用“纯 ReAct 文本正则解析”，还是“原生 Function Calling（`tools` Schema）+ 统一输出解析器”？
- **我的分析与解决方案**：
  - 我选择了 **原生 Function Calling（`tools` Schema）+ 统一 `OutputParser`** 的混合方案。
  - **解决思路**：
    1. 在 `ToolRegistry` 中为每个工具定义 `name`、`description` 和 JSON Schema `parameters`，直接透传给 DeepSeek 的 `tools` 参数，保证参数结构准确。
    2. 自研 `OutputParser` 统一解析模型响应：优先提取 `reasoning_content` 或 `<thought>...</thought>` 作为思考过程，再提取原生 `tool_calls`（并兼容 `<tool_call>{...}</tool_call>` 文本兜底）；若模型偶发输出畸形 JSON，不直接崩溃，而是捕获 `parse_error` 作为错误观测回传给模型，让 Agent 自我修正重试。

### 4. 工具集合设计与跨窗口隔离陷阱
- **AI 提出的问题**：
  > 题目要求至少实现 `calculator`、`search` 及自定义工具（`weather`/`todo`/`read_docs`），是否全部本地确定性实现以保证测试稳定？
- **我的分析与解决方案**：
  - 我决定实现 **5 个内置工具**（`calculator`、`search`、`weather`、`todo`、`read_docs`），其中 `search` 和 `weather` 采用本地确定性 Mock 数据，避免外网波动导致演示或单测失败；`calculator` 用 AST 语法树求值防止代码注入；`read_docs` 限制在 `docs/` 目录防路径穿越。
  - **关键洞察**：如果窗口 1 和窗口 2 共用同一个待办文件，工具调用就会破坏“两个窗口互不影响”的要求。因此我设计通过 `ToolContext(session_id=...)` 将当前会话 ID 注入工具执行期，让 `todo` 按 Session 目录隔离存储（`data/sessions/<session_id>/todos.json`）。

### 5. Session 持久化、Context 取舍与 Memory 召回压缩
- **AI 提出的问题**：
  > Session 如何落盘？思考过程、工具结果是否都要塞入后续历史？`memory.md` 何时召回、放在 Prompt 的哪个位置、超长如何压缩？
- **我的分析与解决方案**：
  - **持久化分层**：我提出用 **JSON 文件记录所有 `session_id` 索引（`data/sessions.json`）**，同时每个 Session 的内容通过 **本地 `memory.md` 持久化**（并配合 `messages.json` 保存活跃窗口精确的 `tool_call_id` 配对结构）。
  - **上下文取舍（自己判断塞入什么）**：只把 `user` 输入、`assistant` 回复/`tool_calls` 与 `tool` 执行结果塞入后续上下文；Agent 的中间思考过程（`thought`）**只记入执行日志，不塞回后续多轮历史**，既节省 Token 又避免早期 CoT 干扰新问题。
  - **Memory 召回时机与放置方式**：每次新一轮对话开始时（Step 1 组装上下文），读取当前 Session 的 `memory.md`，把压缩摘要和关键状态事实放入 `<session_memory>` 块并**注入 System Prompt 尾部**，既能跨轮次、跨重启召回，又不与活跃窗口原文重复。
  - **过长压缩**：当活跃对话超过 `max_context_turns=10` 或 `max_context_chars=12000` 时，按完整用户轮次边界切分（绝不拆散 `assistant(tool_calls)` 与 `tool` 响应对），保留最近 4 轮，将早期轮次浓缩成摘要覆写进 `memory.md`（若压缩调用异常则自动降级为规则抽取摘要）。

### 6. 轮次保护、Trace 日志与测试验证
- **AI 提出的问题**：
  > 最大轮次限制与 Trace 日志如何落地？如何在不暴露真实 API Key 的情况下完成自动化测试？
- **我的分析与解决方案**：
  - 采用**双重限制**（单轮最多 `max_steps=6` 步工具循环防死循环；上下文超 10 轮触发压缩）+ **结构化 JSONL Trace**（终端实时打印可开关 + `trace.jsonl` 持久化落盘）。
  - 测试采用**依赖注入 `LLMClient` 接口 + 离线 `MockLLMClient`** 覆盖 18 个核心场景单测，另设 1 个仅在本地配置了 `DEEPSEEK_API_KEY` 时才运行的真实接口冒烟测试，兼顾离线可复现性与真实可用性。

---

## 二、开发与联调中的问题排查记录

| 阶段 | 发现的问题 | 根因定位 | 我的解决方式 |
| :--- | :--- | :--- | :--- |
| CLI 联调 | 执行 `/memory` 时发现 `Key Facts` 和 `Recent Turn Log` 下方残留初始占位符 `- （暂无）` | `parse_memory_sections()` 解析列表项时未过滤占位文本 | 在解析 Markdown 列表时显式剔除 `- （暂无）`，首次写入真实记录即自动替换 |
| 多窗口测试 | 窗口 2 追问 `"把刚才的周报精简成三句话"` 时，Mock 误触发了 `search("周报 模板")` | Mock 分支中 `"周报"` 的关键词判断排在 `"精简"` 之前 | 调整意图匹配优先级，先匹配具体追问动作（`"精简"`），再匹配初始任务（`"周报"`） |
| 压缩设计 | 若直接对 `messages` 按条数切片截断，可能留下孤立 `role: "tool"` 消息导致接口报错 | OpenAI 协议要求 `tool` 消息必须紧跟对应的 `assistant(tool_calls)` | 实现 `_split_into_turn_groups()`，强制以 `role == "user"` 为边界整轮保留或整轮淘汰 |
| 安全提交 | 既想跑通真实 DeepSeek 工具调用，又不能在代码或测试中写死 Key | 密钥写死或误提交 `.env` 存在泄漏风险 | 仅从环境变量读取 `DEEPSEEK_API_KEY`；将 `.env` 与 `data/` 写入 `.gitignore`；真接口测试使用 `@pytest.mark.skipif` |
