"""5 个内置工具（使用 @tool 声明参数 Schema，代码清晰直观）：
1. calculator  - 安全数学计算
2. search      - 本地模拟知识库检索
3. weather     - 本地模拟天气预报
4. todo        - 按 Session 隔离的待办事项管理
5. read_docs   - 安全读取本地 docs/ 目录参考文档
"""

from __future__ import annotations

import ast
import json
import math
import operator
from pathlib import Path
from typing import Any, Literal

from langchain_core.tools import tool

from mini_agent.tools.registry import ToolRegistry, get_tool_context

# ---------------------------------------------------------------------------
# 1. calculator：安全数学表达式求值（白名单 AST，拒绝任意代码执行）
# ---------------------------------------------------------------------------

_BINARY_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Any] = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_SAFE_FUNCS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "pow": pow,
}


def _eval_ast(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and isinstance(right, (int, float)) and abs(right) > 1000:
            raise ValueError("幂次过大，禁止计算。")
        return _BINARY_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_ast(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_FUNCS.get(node.func.id)
        if fn is None:
            raise ValueError(f"不支持的函数: {node.func.id}")
        return fn(*[_eval_ast(arg) for arg in node.args])
    raise ValueError(f"不支持的表达式语法: {type(node).__name__}")


@tool
def calculator(expression: str) -> str:
    """安全计算数学表达式，支持加减乘除、乘方、取模以及 abs/round/min/max/sqrt/pow。

    Args:
        expression: 要计算的数学表达式，例如 '(150 * 4) + sqrt(144)'。
    """
    expr = expression.strip()
    if not expr:
        raise ValueError("数学表达式不能为空。")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"数学表达式语法错误: {exc.msg}") from exc
    result = _eval_ast(tree)
    return json.dumps({"expression": expr, "result": result}, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 2. search：本地模拟知识库检索（无需联网，测试稳定）
# ---------------------------------------------------------------------------

_MOCK_SEARCH_CORPUS: list[dict[str, str]] = [
    {
        "title": "高效技术周报撰写指南（STAR 与结果导向）",
        "url": "https://mock.kb/weekly-report-guide",
        "snippet": "好的技术周报应包含：1) 本周核心产出（量化指标如延迟降低/缺陷清零）；2) 关键风险与阻塞项及应对方案；3) 下周 Top 3 优先级计划。",
        "keywords": "周报 模板 汇报 工作 总结 产出 计划 weekly report",
    },
    {
        "title": "北京与华北地区秋冬季出行及降温穿搭建议",
        "url": "https://mock.kb/beijing-weather-tips",
        "snippet": "大风或降温天气建议采用洋葱穿衣法，早晚温差大需备防风外套；雨雪天建议提前 20 分钟出发并携带雨具。",
        "keywords": "北京 天气 出行 穿衣 雨伞 降温 大风 weather",
    },
    {
        "title": "上海与长三角梅雨/阴雨天气通勤提示",
        "url": "https://mock.kb/shanghai-rain-tips",
        "snippet": "上海阴雨天湿度较高，建议随身携带折叠伞与防水鞋套，关注地铁换乘站点积水提示。",
        "keywords": "上海 天气 下雨 雨伞 通勤 杭州 weather",
    },
    {
        "title": "AI Agent 核心架构：ReAct 循环与上下文工程",
        "url": "https://mock.kb/agent-architecture",
        "snippet": "最小可用 Agent 通常由感知-决策-行动循环、Tool Registry、Session 隔离与 Context Compression 组成；中间思考过程适合记录到 Trace 而不重复塞入长对话历史。",
        "keywords": "agent react loop context memory tool llm architecture",
    },
]


@tool
def search(query: str, top_k: int = 3) -> str:
    """检索本地模拟知识库（涵盖周报规范、出行建议、Agent 架构等主题）。

    Args:
        query: 检索关键词或问题，例如 '周报 模板' 或 '北京 出行'。
        top_k: 返回结果条数（1-5，默认 3）。
    """
    q = query.strip()
    if not q:
        raise ValueError("检索关键词不能为空。")
    k = max(1, min(int(top_k), 5))

    terms = [t.lower() for t in q.replace("，", " ").replace(",", " ").split() if t.strip()]
    scored: list[tuple[int, dict[str, str]]] = []
    for doc in _MOCK_SEARCH_CORPUS:
        haystack = f"{doc['title']} {doc['snippet']} {doc['keywords']}".lower()
        score = sum(2 if term in doc["title"].lower() else 1 for term in terms if term in haystack)
        if score == 0:
            lower_q = q.lower()
            for idx in range(max(1, len(lower_q) - 1)):
                bigram = lower_q[idx : idx + 2]
                if len(bigram) == 2 and bigram in haystack:
                    score += 1
        if score > 0:
            scored.append((score, doc))

    scored.sort(key=lambda item: item[0], reverse=True)
    results = [
        {"title": doc["title"], "url": doc["url"], "snippet": doc["snippet"]}
        for _, doc in scored[:k]
    ]
    if not results:
        results = [
            {
                "title": f"模拟检索结果: {q}",
                "url": "https://mock.kb/general",
                "snippet": f"未在本地知识库命中精确词条，以下为针对“{q}”的模拟检索摘要。",
            }
        ]
    return json.dumps({"query": q, "results": results}, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 3. weather：本地模拟天气查询
# ---------------------------------------------------------------------------

_MOCK_WEATHER: dict[str, dict[str, dict[str, str]]] = {
    "北京": {
        "today": {"condition": "晴转多云，北风 3-4 级", "temp_c": "6°C ~ 15°C", "advice": "昼夜温差较大，建议穿风衣或薄羽绒"},
        "tomorrow": {"condition": "小雨转阴", "temp_c": "4°C ~ 11°C", "advice": "明日有降雨且降温，记得带伞并添衣"},
    },
    "上海": {
        "today": {"condition": "多云到阴，偶有阵雨", "temp_c": "14°C ~ 20°C", "advice": "建议随身带一把折叠伞"},
        "tomorrow": {"condition": "中雨", "temp_c": "13°C ~ 17°C", "advice": "明日雨势明显，尽量提前出门并注意路滑"},
    },
    "杭州": {
        "today": {"condition": "阴天", "temp_c": "13°C ~ 19°C", "advice": "体感微凉，适合长袖外套"},
        "tomorrow": {"condition": "阵雨", "temp_c": "12°C ~ 16°C", "advice": "出门记得带雨具"},
    },
    "深圳": {
        "today": {"condition": "晴朗微风", "temp_c": "21°C ~ 28°C", "advice": "天气舒适，注意防晒补水"},
        "tomorrow": {"condition": "多云", "temp_c": "22°C ~ 27°C", "advice": "适宜户外活动"},
    },
    "成都": {
        "today": {"condition": "阴有小雨", "temp_c": "11°C ~ 16°C", "advice": "湿冷感明显，注意保暖带伞"},
        "tomorrow": {"condition": "多云间晴", "temp_c": "10°C ~ 18°C", "advice": "早晚微凉"},
    },
}
_CITY_ALIASES = {
    "beijing": "北京",
    "shanghai": "上海",
    "hangzhou": "杭州",
    "shenzhen": "深圳",
    "chengdu": "成都",
}


@tool
def weather(city: str, day: Literal["today", "tomorrow"] = "today") -> str:
    """查询指定城市今天或明天的天气预报及穿衣/出行建议（Mock 数据）。

    Args:
        city: 城市名称，如 '北京'、'上海'、'深圳'、'杭州'、'成都'。
        day: 查询日期，'today'（今天）或 'tomorrow'（明天）。
    """
    city_clean = city.strip()
    if not city_clean:
        raise ValueError("城市名称不能为空。")
    city_name = _CITY_ALIASES.get(city_clean.lower(), city_clean)
    day_key = "tomorrow" if day.strip().lower() in {"tomorrow", "明天", "明日"} else "today"

    city_data = _MOCK_WEATHER.get(city_name)
    forecast = (
        city_data[day_key]
        if city_data is not None
        else {
            "condition": "多云（模拟数据）",
            "temp_c": "15°C ~ 22°C",
            "advice": "未命中预设城市，返回默认模拟预报",
        }
    )
    return json.dumps({"city": city_name, "day": day_key, **forecast}, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 4. todo：按当前 Session 隔离持久化的待办事项工具
# ---------------------------------------------------------------------------

def _todos_file_for_current_session() -> tuple[str, Path]:
    ctx = get_tool_context()
    path = ctx.data_dir / "sessions" / ctx.session_id / "todos.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return ctx.session_id, path


@tool
def todo(
    action: Literal["add", "list", "complete", "delete"],
    title: str = "",
    priority: Literal["low", "medium", "high"] = "medium",
    due: str = "",
    todo_id: int | None = None,
) -> str:
    """管理当前独立 Session 的待办事项列表（增、查、完成、删除）。不同窗口互不干扰。

    Args:
        action: 操作类型：add / list / complete / delete。
        title: 待办标题（action=add 时必填）。
        priority: 优先级：low / medium / high（默认 medium）。
        due: 截止时间说明，如 '明天上午'、'本周五'。
        todo_id: 待办 ID（action=complete 或 delete 时必填）。
    """
    session_id, path = _todos_file_for_current_session()
    todos: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
    act = action.strip().lower()

    if act == "list":
        return json.dumps({"session_id": session_id, "count": len(todos), "todos": todos}, ensure_ascii=False)

    if act == "add":
        clean_title = title.strip()
        if not clean_title:
            raise ValueError("action='add' 时必须提供 title。")
        next_id = max((item["id"] for item in todos), default=0) + 1
        item = {
            "id": next_id,
            "title": clean_title,
            "priority": priority.lower(),
            "due": due,
            "done": False,
        }
        todos.append(item)
        path.write_text(json.dumps(todos, ensure_ascii=False, indent=2), encoding="utf-8")
        return json.dumps({"session_id": session_id, "added": item, "total": len(todos)}, ensure_ascii=False)

    if act in {"complete", "delete"}:
        if todo_id is None:
            raise ValueError(f"action='{act}' 时必须提供 todo_id。")
        for idx, item in enumerate(todos):
            if item["id"] == int(todo_id):
                if act == "complete":
                    item["done"] = True
                    path.write_text(json.dumps(todos, ensure_ascii=False, indent=2), encoding="utf-8")
                    return json.dumps({"session_id": session_id, "completed": item}, ensure_ascii=False)
                removed = todos.pop(idx)
                path.write_text(json.dumps(todos, ensure_ascii=False, indent=2), encoding="utf-8")
                return json.dumps({"session_id": session_id, "deleted": removed}, ensure_ascii=False)
        raise ValueError(f"Session '{session_id}' 中未找到 todo_id={todo_id}。")

    raise ValueError(f"不支持的操作 '{action}'，请使用 add / list / complete / delete。")


# ---------------------------------------------------------------------------
# 5. read_docs：受限读取本地 docs 目录文档（带路径穿越拦截）
# ---------------------------------------------------------------------------

@tool
def read_docs(filename: str = "list") -> str:
    """读取本地 docs 目录下的参考文档（如周报模板、报销与值班规范）。传入 'list' 查看可用文档列表。

    Args:
        filename: 文档文件名（如 'sample_handbook.md'），或传 'list' 列出所有文档。
    """
    ctx = get_tool_context()
    docs_root = ctx.docs_dir.resolve()
    if not docs_root.is_dir():
        return json.dumps({"files": [], "message": "docs 目录不存在。"}, ensure_ascii=False)

    name = filename.strip()
    if not name or name.lower() == "list":
        files = sorted(p.name for p in docs_root.iterdir() if p.is_file())
        return json.dumps({"docs_dir": str(ctx.docs_dir), "files": files}, ensure_ascii=False)

    target = (docs_root / name).resolve()
    try:
        target.relative_to(docs_root)
    except ValueError as exc:
        raise ValueError("拒绝访问：禁止路径穿越读取 docs 目录以外的文件。") from exc

    if not target.is_file():
        available = sorted(p.name for p in docs_root.iterdir() if p.is_file())
        raise FileNotFoundError(f"未找到文档 '{name}'，可用文档: {available}")

    return json.dumps({"filename": target.name, "content": target.read_text(encoding="utf-8")}, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 工具注册工厂
# ---------------------------------------------------------------------------

def create_default_registry() -> ToolRegistry:
    """创建并注册全部 5 个默认内置工具。"""
    registry = ToolRegistry()
    for t in (calculator, search, weather, todo, read_docs):
        registry.register(t)
    return registry
