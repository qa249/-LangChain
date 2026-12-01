"""冒烟测试：覆盖检索、工具、Agent 全链路（全部离线，无需 API Key）。

运行方式（二选一）：
    python tests/test_smoke.py
    pytest tests/ -v
"""
from __future__ import annotations

import sys
from pathlib import Path

# 允许直接以脚本方式运行：把项目根目录加入 sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cinema_agent.agent import CinemaAgent  # noqa: E402
from cinema_agent.rag import build_retriever, load_documents  # noqa: E402
from cinema_agent.tools import query_order, query_schedule, search_knowledge  # noqa: E402


def test_knowledge_loaded() -> None:
    docs = load_documents()
    assert len(docs) >= 15, f"知识片段过少：{len(docs)}"
    print(f"  [ok] 知识库切分出 {len(docs)} 个片段")


def test_retriever_hit() -> None:
    retriever = build_retriever()
    docs = retriever.invoke("退票手续费怎么收")
    assert docs, "检索未命中"
    assert "退票" in docs[0].page_content, f"召回第一条不相关：{docs[0].page_content[:40]}"
    print(f"  [ok] 检索命中：{docs[0].page_content.splitlines()[0]}")


def test_search_tool() -> None:
    result = search_knowledge.invoke({"query": "会员日几折"})
    assert "会员日" in result or "积分" in result
    print("  [ok] search_knowledge 工具正常")


def test_order_tool() -> None:
    result = query_order.invoke({"order_id": "ORD1001"})
    assert "流浪地球3" in result and "已出票" in result
    missing = query_order.invoke({"order_id": "ORD9999"})
    assert "未查询到" in missing
    print("  [ok] query_order 工具正常（含未命中提示）")


def test_schedule_tool() -> None:
    result = query_schedule.invoke({"movie": "流浪地球3"})
    assert "19:30" in result
    empty = query_schedule.invoke({"movie": "不存在的片子"})
    assert "暂无" in empty
    print("  [ok] query_schedule 工具正常（含无排片提示）")


def test_agent_end_to_end() -> None:
    agent = CinemaAgent(offline=True, verbose=False)

    policy = agent.chat("退票要收多少手续费？")
    assert policy and "退" in policy, f"政策类回答异常：{policy}"

    order = agent.chat("帮我查一下订单 ORD1001")
    assert "流浪地球3" in order, f"订单类回答异常：{order}"

    schedule = agent.chat("今天《流浪地球3》还有几点的场次？")
    assert "19:30" in schedule, f"排片类回答异常：{schedule}"

    unknown = agent.chat("你们支持用比特币买爆米花吗？")
    assert "人工" in unknown or "转接" in unknown, f"兜底逻辑未触发：{unknown}"

    print("  [ok] Agent 全链路：政策问答 / 订单查询 / 排片查询 / 兜底转人工")


if __name__ == "__main__":
    print("开始冒烟测试（离线模式，不需要 API Key）\n")
    tests = [
        test_knowledge_loaded,
        test_retriever_hit,
        test_search_tool,
        test_order_tool,
        test_schedule_tool,
        test_agent_end_to_end,
    ]
    for test in tests:
        print(f"-> {test.__name__}")
        test()
    print(f"\n全部 {len(tests)} 项测试通过 ✅")
