# 星幕影城 · 智能客服 Agent（RAG + LangChain 极简版）

一个**开箱即跑**的智能客服 Agent 示例：用 RAG 检索影城知识库，用 LangChain 的
Tool Calling 让模型自己决定「查知识库 / 查订单 / 查排片 / 转人工」。

全部代码约 700 行（含大量中文注释），核心逻辑不到 300 行；依赖只有 4 个包，
**不装 PyTorch、不下载向量模型、不用 API Key 也能完整跑通**。

```
用户 > 退票要收多少手续费？

  [第1步] 调用工具 search_knowledge({'query': '退票要收多少手续费？'})
          -> 知识库命中 1 条：

小幕 > 普通场次开场前 2 小时以上可申请退票，收取票面价 10% 的手续费；
       开场前 2 小时内不支持退票，可到前台协商改签。
```

---

## 特性

- **真 Agent，不是套壳问答**：模型自主选择工具、多轮决策、结果回填，完整走通 ReAct 循环
- **RAG 全链路**：文档切分 → 向量化 → 相似度召回 → 上下文注入，每一环都可单独替换
- **双阈值过滤**：绝对相似度 + 相对最优匹配，把「凑数片段」挡在上下文之外，避免答非所问
- **转人工兜底**：查不到、要投诉、涉退款争议时自动建工单，不会硬编答案
- **离线自检**：内置规则模拟模型，无 API Key 也能演示和跑测试，答辩不惧断网
- **零重依赖**：Hashing TF-IDF 纯 numpy 实现，`pip install` 十几秒，启动毫秒级
- **标准接口**：检索器是 LangChain `BaseRetriever`，可无痛换成 Chroma / Milvus + bge

## 目录结构

```
cinema/
├── main.py                    # 入口：python main.py
├── cinema_agent/
│   ├── config.py              # 配置集中管理（.env 覆盖）
│   ├── rag.py                 # 分词 / 向量化 / 切分 / 检索器
│   ├── tools.py               # 4 个工具：知识库、订单、排片、转人工
│   ├── agent.py               # ReAct 循环 + 系统提示词
│   ├── offline_llm.py         # 离线演示模型（无需 API Key）
│   └── cli.py                 # 命令行交互
├── data/
│   ├── cinema_faq.md          # 知识库（23 条 FAQ，可直接增删）
│   ├── orders.json            # 模拟订单数据
│   └── schedule.json          # 模拟排片数据
├── tests/test_smoke.py        # 冒烟测试（离线可跑）
├── requirements.txt
├── pyproject.toml
└── .env.example
```

---

## 快速开始

### 第 1 步：安装依赖

任选一种（推荐 uv，秒装）：

```bash
# 方式一：uv
uv venv .venv
uv pip install -r requirements.txt

# 方式二：venv + pip
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
```

### 第 2 步：配置大模型（可跳过）

复制 `.env.example` 为 `.env`，填入任意 **OpenAI 兼容接口** 的 Key：

```ini
OPENAI_API_KEY=sk-你的key
OPENAI_BASE_URL=https://api.deepseek.com/v1
CHAT_MODEL=deepseek-chat
```

DeepSeek 注册有免费额度，也可以换成通义千问、智谱 GLM、Kimi，`.env.example` 里都写了示例。

> 没有 Key 也能跑：程序会自动降级到离线演示模式，用规则模拟模型的工具选择。

### 第 3 步：运行

```bash
python main.py                 # 交互对话（无 Key 自动降级离线）
python main.py --demo          # 一键演示 4 个典型问题
python main.py -q "发票怎么开"  # 只问一句
python main.py --offline       # 强制离线模式
python main.py --quiet         # 关闭工具调用轨迹
```

### 第 4 步：跑测试

```bash
python tests/test_smoke.py     # 或 pytest tests/ -v
```

预期输出：6 项测试全部通过，覆盖 检索命中 / 4 个工具 / Agent 全链路 / 兜底转人工。

---

## 工作原理

### 一、RAG 检索链路

```
data/*.md
   │  ① 按 "###" 小节切分（一节 = 一个知识点，语义完整、来源可追溯）
   ▼
Document 列表
   │  ② 分词：中文取「单字 + 相邻二字」并过滤停用字
   ▼
token 序列
   │  ③ Hashing TF-IDF → 512 维稀疏向量，L2 归一化
   ▼
向量矩阵（23 × 512）
   │  ④ 查询向量与矩阵做点积 = 余弦相似度，取 top-k
   ▼
双阈值过滤 ──► 命中片段 / 空结果（触发转人工）
```

三个关键设计：

1. **标题加权 ×4**：标题就是这一节的主题标签。长正文会把"退票""发票"这类关键词稀释，
   给标题额外权重后，同类问题的相似度从 0.19 提到 0.35。
2. **停用字过滤**：「的了吗怎么你们」这类字没有区分度，留着会让所有文档越来越像。
3. **双阈值**：`max(0.22, 最高分 × 0.55)`。实测相关问题最低 0.29，无关问题最高 0.21，
   单靠绝对阈值会误判，叠加相对阈值后噪声片段能被干净地挡掉。

### 二、Agent 决策循环

```
系统提示词 + 用户问题
        │
        ▼
   调用 LLM ──► 返回 tool_calls？──否──► 输出最终答案
        │是
        ▼
   按名字派发工具 ──► 结果包成 ToolMessage 回填
        │
        └──► 回到 LLM（最多 MAX_ROUNDS 轮）
```

核心代码只有 30 行（`agent.py` 的 `chat()`）：

```python
for step in range(settings.max_rounds):
    ai_message = self.llm.invoke(messages)
    messages.append(ai_message)

    if not ai_message.tool_calls:          # 不再调工具 = 想好了答案
        answer = _as_text(ai_message.content)
        break

    for call in ai_message.tool_calls:     # 逐个执行，结果回填
        observation = execute_tool(call["name"], call["args"])
        messages.append(ToolMessage(content=observation, tool_call_id=call["id"]))
```

**为什么不用 `AgentExecutor`？**

LangChain 1.x 已把 `langchain.agents.AgentExecutor` 拆分到 `langchain-classic`，
网上大量教程代码会直接 `ImportError`。手写循环不依赖这层 API，升级不炸，
而且中间消息全在眼皮底下，打印轨迹、加记忆、做兜底都更直接。

### 三、工具设计

| 工具 | 触发场景 | 说明 |
| :--- | :--- | :--- |
| `search_knowledge` | 退改签、会员、优惠券、儿童票等规则问题 | RAG 检索知识库 |
| `query_order` | 用户提供了订单号（ORD1001） | 查模拟订单系统 |
| `query_schedule` | 排片、场次、余票、票价 | 查模拟排片系统 |
| `transfer_to_human` | 查不到、要投诉、退款争议、明确要人工 | 兜底建工单 |

工具能不能被正确调用，**90% 取决于 docstring**——模型是读这段文字来决定用不用它的。
所以每个 tool 的注释都写清了「什么时候用、参数长什么样、不要做什么」。

---

## 换成生产方案

### 替换向量库（Chroma / Milvus）

`rag.py` 的 `LocalRetriever` 继承自 `BaseRetriever`，只要新实现三个字段即可替换，
`tools.py` 和 `agent.py` 一行都不用改：

```python
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

vectorstore = Chroma.from_documents(
    documents, HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
```

### 接真实业务系统

把 `tools.py` 里的 `_load_json` 换成 HTTP 请求或数据库查询即可，例如：

```python
@tool
def query_order(order_id: str) -> str:
    """..."""
    resp = requests.get(f"{API_BASE}/orders/{order_id}", timeout=5)
    return resp.json().get("summary", "未查询到订单")
```

### 继续扩展的方向

- **意图前置分类**：先判断是售前/售中/售后，再决定激活哪几个工具，减少无效调用
- **流式输出**：把 `invoke` 换成 `stream`，配合 SSE 推到前端
- **多渠道接入**：外面套一层 FastAPI，接微信公众号 / 企业微信 / 网页挂件
- **会话持久化**：把 `self.history` 落到 Redis，实现多实例共享上下文
- **效果评估**：用历史对话构造「问题-标准答案」测试集，量化召回率与答案准确率

---

## 常见问题

**Q：检索总是返回空，机器人一直说转人工？**
A：先跑 `python tests/test_smoke.py` 看检索是否正常。若正常，说明问法和知识库用词差太远，
在对应 FAQ 的标题括号里补几个用户的口语说法即可（本项目已内置这种「同义词扩展」写法）。

**Q：想用自己的知识库？**
A：直接改 `data/cinema_faq.md`，保持 `### 主题（同义词1、同义词2）` + 正文的格式，
程序启动时自动重建索引。换成其他 `.md` 文件也可以，会一起加载。

**Q：能商用于真实客服场景吗？**
A：这个项目定位是**教学与原型验证**，订单/排片是假数据。要上线还需补：鉴权、
对话持久化、限流、敏感词与合规审核、人工坐席工作台、监控告警。

**Q：为什么相似度看起来只有 0.3 那么低？**
A：TF-IDF 类稀疏向量的绝对值本来就低，看**相对排序**而不是绝对数字。
阈值是按本知识库实测分布定的，换知识库后建议重新看一遍分布再调 `MIN_SCORE`。

---

## 上传到 GitHub

```bash
cd cinema
git init
git add .
git commit -m "feat: 影院智能客服 Agent（RAG + LangChain 极简版）"
git branch -M main
git remote add origin https://github.com/<你的用户名>/cinema-cs-agent.git
git push -u origin main
```

> `.gitignore` 已排除 `.env`、`.venv`、`__pycache__`。
> **提交前务必确认 `.env` 没被加进去**，API Key 泄露会被盗刷。

## License

[MIT](LICENSE)
