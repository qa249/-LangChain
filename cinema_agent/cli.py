"""命令行入口：交互对话 / 单次提问 / 离线自检。"""
from __future__ import annotations

import argparse
import sys

from .agent import CinemaAgent
from .config import settings

BANNER = r"""
============================================================
  星幕影城 · 智能客服 Agent (RAG + LangChain 极简版)
  模型: {model}   模式: {mode}
  输入 exit / 退出 结束对话，输入 /reset 清空上下文
============================================================
"""

DEMO_QUESTIONS = [
    "退票要收多少手续费？",
    "帮我查一下订单 ORD1001 的状态",
    "今天《流浪地球3》还有几点的场次？",
    "你们影院能带外面的食物进去吗？",
]


def _print_answer(text: str) -> None:
    print(f"\n小幕 > {text}\n")


def run_demo(agent: CinemaAgent) -> None:
    """离线演示：连跑几个典型问题，直观展示 Agent 的决策路径。"""
    for question in DEMO_QUESTIONS:
        print(f"用户 > {question}")
        _print_answer(agent.chat(question))


def run_once(agent: CinemaAgent, question: str) -> str:
    answer = agent.chat(question)
    _print_answer(answer)
    return answer


def run_interactive(agent: CinemaAgent) -> None:
    print("现在可以开始提问了（直接输入问题后回车）。")
    while True:
        try:
            question = input("用户 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见，祝你观影愉快！")
            break

        if question.lower() in {"exit", "quit", "q", "退出", "再见"}:
            print("再见，祝你观影愉快！")
            break
        if question.lower() in {"/reset", "reset"}:
            agent.reset()
            print("已清空对话上下文。\n")
            continue
        if not question:
            continue

        _print_answer(agent.chat(question))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="星幕影城智能客服 Agent（RAG + LangChain）"
    )
    parser.add_argument("--offline", action="store_true", help="使用离线规则模型，不需要 API Key")
    parser.add_argument("--demo", action="store_true", help="离线模式下先依次演示 4 个典型问题")
    parser.add_argument("-q", "--question", help="只回答一个问题后退出")
    parser.add_argument("--quiet", action="store_true", help="不打印工具调用轨迹")
    args = parser.parse_args(argv)

    offline = args.offline or args.demo
    if not offline and not settings.api_key:
        print("[提示] 未检测到 OPENAI_API_KEY，已自动切换到离线演示模式。")
        print("       配置方法见 README「第 2 步：配置大模型」。\n")
        offline = True

    mode = "离线演示（规则模拟）" if offline else "在线大模型"
    print(BANNER.format(model=settings.model if not offline else "OfflineDemoModel", mode=mode))

    try:
        agent = CinemaAgent(offline=offline, verbose=not args.quiet)
    except RuntimeError as exc:
        print(f"[错误] {exc}")
        return 1

    if args.question:
        run_once(agent, args.question)
        return 0

    if args.demo:
        run_demo(agent)

    run_interactive(agent)
    return 0


if __name__ == "__main__":
    sys.exit(main())
