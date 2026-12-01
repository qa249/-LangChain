"""Agent 可调用的工具集。

工具是 Agent 与外部世界交互的唯一入口，所以每个工具都要满足三点：
1. 单一职责：一件事一个工具，参数尽量少；
2. docstring 写清楚"什么时候用、参数是什么"——大模型完全靠这段文字选工具；
3. 返回字符串：结构化文本比 JSON 更好懂，模型不容易解析出错。
"""
from __future__ import annotations

import json
from datetime import date, datetime
from typing import Any

from langchain_core.documents import Document
from langchain_core.tools import tool

from .config import DATA_DIR
from .rag import build_retriever


def _load_json(filename: str) -> Any:
    path = DATA_DIR / filename
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))



# 工具 1：RAG 知识库检索（核心）

@tool
def search_knowledge(query: str) -> str:
    """在影城客服知识库中检索业务规则答案。

    适用于退改签政策、会员积分、优惠券、取票入场、儿童票、发票、包场等
    规则类问题。query 传入用户问题的核心关键词（如"退票手续费"），
    不要传整句话。

    返回命中的知识片段及相似度；如果返回"未收录"，说明知识库没有这块内容，
    应当建议用户转人工。
    """
    retriever = build_retriever()
    docs: list[Document] = retriever.invoke(query)

    if not docs:
        return "知识库未收录与该问题相关的内容。"

    lines = [f"知识库命中 {len(docs)} 条："]
    for i, doc in enumerate(docs, start=1):
        lines.append(
            f"[{i}] 来源={doc.metadata.get('source')} 相似度={doc.metadata.get('score')}\n"
            f"{doc.page_content}"
        )
    return "\n\n".join(lines)



# 工具 2：订单查询（模拟业务系统）

@tool
def query_order(order_id: str) -> str:
    """根据订单号查询订单详情（影片、场次、座位、金额、出票状态、取票码）。

    order_id 形如 ORD1001。只有在用户提供了订单号时才调用；
    用户没给订单号，应先向用户索要，不要臆造订单号。
    """
    orders = _load_json("orders.json")
    key = order_id.strip().upper()
    order = orders.get(key)

    if not order:
        return (
            f"未查询到订单 {key}。"
            "请让用户核对订单号（形如 ORD1001），或提供购票手机号转人工核实。"
        )

    seats = "、".join(order.get("seats", []))
    return (
        f"订单 {key}：\n"
        f"- 影片：{order['movie']}\n"
        f"- 场次：{order['showtime']}　影厅：{order['hall']}\n"
        f"- 座位：{seats}\n"
        f"- 金额：{order['amount']} 元　渠道：{order['channel']}\n"
        f"- 状态：{order['status']}\n"
        f"- 取票码：{order['pickup_code']}"
    )



# 工具 3：排片查询

@tool
def query_schedule(movie: str = "") -> str:
    """查询影片排片与余票。

    movie 传影片名（如"流浪地球3"）或留空查询全部在映影片。
    返回日期、时间、影厅、版本、票价和剩余座位数。
    """
    rows: list[dict[str, Any]] = _load_json("schedule.json")
    if not isinstance(rows, list):
        return "排片数据不可用。"

    keyword = movie.strip().replace(" ", "")
    matched = [r for r in rows if keyword and keyword in r["movie"]] if keyword else rows

    if not matched:
        titles = sorted({r["movie"] for r in rows})
        return f"暂无《{movie}》的排片。当前在映影片：{'、'.join(titles)}。"

    today = date.today().isoformat()
    lines = [f"《{matched[0]['movie']}》排片："] if keyword else ["全部在映排片："]
    for row in matched:
        tag = "（今天）" if row["date"] == today else ""
        lines.append(
            f"- {row['date']}{tag} {row['time']}　{row['hall']}　{row['version']}　"
            f"¥{row['price']}　余票 {row['seats_left']}"
        )
    return "\n".join(lines)



# 工具 4：转人工（兜底）

@tool
def transfer_to_human(reason: str) -> str:
    """转接人工客服。当知识库查不到答案、用户明确要求人工、
    或涉及退款争议、投诉、包场报价等需要人工介入的场景时调用。

    reason 简述转接原因，会一并同步给人工坐席。
    """
    ticket = datetime.now().strftime("%m%d%H%M%S")
    return (
        f"已为你创建人工工单 #{ticket}，转接原因：{reason}。\n"
        "人工客服将在 30 秒内接入，服务时间 09:30-22:30；非服务时段会留言并在次日优先回电。"
    )


# 工具注册表：Agent 依赖它按名字派发调用
ALL_TOOLS = [search_knowledge, query_order, query_schedule, transfer_to_human]
TOOL_MAP = {t.name: t for t in ALL_TOOLS}
