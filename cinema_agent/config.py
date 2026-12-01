"""全局配置。

所有可变参数都收敛到这里，并通过 .env 覆盖，避免配置散落在业务代码里。
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# 项目根目录：cinema/
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# 读取项目根目录下的 .env（不存在时静默跳过）
load_dotenv(BASE_DIR / ".env")


class Settings:
    """运行时配置。字段名与 .env 中的变量一一对应。"""

    # 大模型（任何 OpenAI 兼容接口均可：DeepSeek / 通义千问 / Kimi / 智谱 ...）
    api_key: str = os.getenv("OPENAI_API_KEY", "")
    base_url: str = os.getenv("OPENAI_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    model: str = os.getenv("CHAT_MODEL", "qwen-plus")
    temperature: float = float(os.getenv("TEMPERATURE", "0"))

    # 检索参数
    top_k: int = int(os.getenv("TOP_K", "4"))          # 每次召回的知识片段数
    min_score: float = float(os.getenv("MIN_SCORE", "0.22"))  # 低于该相似度视为没查到

    # Agent 参数
    max_rounds: int = int(os.getenv("MAX_ROUNDS", "6"))      # 单轮问答最多工具调用轮数
    history_turns: int = int(os.getenv("HISTORY_TURNS", "3"))  # 保留最近几轮对话


settings = Settings()
