"""离线演示模型：不需要 API Key 也能跑通整条 Agent 链路。

用途：
    1. 没有大模型账号时，验证 RAG 检索、工具调用、多轮记忆是否正常；
    2. 答辩现场网络不稳时兜底演示；
    3. 单元测试里替代真实 LLM，避免测试依赖外部接口。

原理：
    继承 LangChain 的 BaseChatModel，用规则模拟"模型判断该调哪个工具"，
    但**走的是和真实模型完全相同的 tool_calls 协议**，所以上层 Agent 代码一行都不用改。
"""
from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from .config import DATA_DIR

ORDER_RE = re.compile(r"ORD\s*\d{4}", re.IGNORECASE)
HUMAN_KEYWORDS = ("人工", "投诉", "经理", "客服电话", "退款不到", "退不了")
SCHEDULE_KEYWORDS = ("排片", "场次", "几点", "还有票", "余票", "上映", "今天放", "票价", "多少钱")


class OfflineDemoModel(BaseChatModel):
    """规则驱动的假模型，接口与 ChatOpenAI 一致。"""

    bound_tools: list[Any] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "offline-demo"

    # bind_tools 在真实模型里是"把工具描述发给服务端"，这里只需记下来
    def bind_tools(self, tools: Any, **kwargs: Any) -> "OfflineDemoModel":
        return self.model_copy(update={"bound_tools": list(tools)})


    # 核心：根据消息列表决定"继续调工具"还是"给最终答案"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        question = self._last_question(messages)
        tool_messages = [m for m in messages if isinstance(m, ToolMessage)]

        # 已经有工具结果 -> 组装最终回答
        if tool_messages:
            content = self._compose(tool_messages[-1].content)
            return self._result(AIMessage(content=content))

        # 还没有工具结果 -> 发一个 tool_call
        name, args = self._decide(question)
        ai = AIMessage(
            content="",
            tool_calls=[
                {"name": name, "args": args, "id": f"call_{name}_1", "type": "tool_call"}
            ],
        )
        return self._result(ai)

    #内部工具方法
    @staticmethod
    def _result(message: AIMessage) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=message)])

    @staticmethod
    def _last_question(messages: list[BaseMessage]) -> str:
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                return msg.content if isinstance(msg.content, str) else str(msg.content)
        return ""

    def _decide(self, question: str) -> tuple[str, dict[str, Any]]:
        q = question.strip()

        match = ORDER_RE.search(q)
        if match:
            return "query_order", {"order_id": match.group(0).replace(" ", "").upper()}

        if any(word in q for word in HUMAN_KEYWORDS):
            return "transfer_to_human", {"reason": "用户咨询涉及人工介入"}

        if any(word in q for word in SCHEDULE_KEYWORDS):
            return "query_schedule", {"movie": self._guess_movie(q)}

        return "search_knowledge", {"query": q}

    @staticmethod
    def _guess_movie(question: str) -> str:
        """从问题里匹配一个已知片名，匹配不到就返回空串（查全部排片）。"""
        path = DATA_DIR / "schedule.json"
        if not path.exists():
            return ""
        try:
            rows = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return ""
        for title in {row["movie"] for row in rows}:
            if title in question:
                return title
        return ""

    @staticmethod
    def _compose(observation: Any) -> str:
        text = str(observation).strip()

        if any(word in text for word in ("未收录", "未查询到", "暂无")):
            return f"{text}\n\n这个问题建议转接人工客服进一步核实，我可以帮你转接。"

        if text.startswith("知识库命中"):
            # 丢掉"来源/相似度"这类内部信息，只留正文，避免暴露检索细节
            block = text.split("\n\n", 1)[1] if "\n\n" in text else text
            body = "\n".join(line for line in block.splitlines() if not line.startswith("["))
            return f"（离线演示模式）{_clean_title(body).strip()}"

        return f"（离线演示模式）{text}"


def _clean_title(body: str) -> str:
    """把 "### 退票政策（退票、退款...）" 还原成自然标题 "退票政策"。"""
    lines = body.splitlines()
    if lines:
        title = re.sub(r"^#+\s*", "", lines[0])
        title = re.sub(r"（[^）]*）", "", title).strip()
        lines[0] = f"{title}：" if title else ""
    return "\n".join(lines)
