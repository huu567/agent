# LLM 上下文累积与 Token 消耗说明

## 为什么会消耗大量 Token？

每次调用 LLM，`messages` 里的**所有内容都要重新发送一遍**——DeepSeek 是无状态的，它不记得上一次请求，每次都从零开始读完整历史。

```
第1轮发送：[system, user₁]                                         → 约 200 tokens
第2轮发送：[system, user₁, assistant₁, user₂]                     → 约 500 tokens
第3轮发送：[system, user₁, assistant₁, user₂, assistant₂, user₃]  → 约 900 tokens
...
第N轮发送：之前所有内容 + 新消息                                    → 线性增长 📈
```

调用工具时尤其严重，因为工具返回结果（如网页内容、命令输出）也会进入 `messages`。

---

## 工业界的 4 种主流解法

| 方案 | 原理 | 适用场景 | 代价 |
|---|---|---|---|
| **① 滑动窗口** | 只保留最近 N 条消息，丢弃最早的 | 一般聊天 | 丢失远期记忆 |
| **② 摘要压缩** | 超出阈值时，让 LLM 把旧消息摘要成一段话 | 长对话 | 额外一次 LLM 调用 |
| **③ RAG 检索** | 把历史存入向量数据库，每次只检索相关片段注入 | 超长会话、知识库 | 架构复杂 |
| **④ 工具结果截断** | 工具返回内容只保留摘要/前N字符 | 工具密集型 Agent | 可能丢失细节 |

本项目的 `web_fetch` 已经实现了方案④的雏形：

```python
# 截断过长内容
max_len = 8000
if len(text) > max_len:
    text = text[:max_len] + f"\n...(内容已截断，原始长度 {len(text)} 字符)"
```

---

## 最简单的"滑动窗口"改法

在 `llm_call` 调用前加一个裁剪函数：

```python
def trim_messages(messages: List[Dict], max_turns: int = 10) -> List[Dict]:
    """
    保留 system prompt + 最近 max_turns 条非 system 消息，
    避免 context 无限膨胀。
    """
    system = [m for m in messages if (m if isinstance(m, dict) else vars(m)).get("role") == "system"]
    others = [m for m in messages if (m if isinstance(m, dict) else vars(m)).get("role") != "system"]
    return system + others[-max_turns:]
```

然后调用时改为：

```python
assistant_msg = llm_call(trim_messages(messages))
```

> ⚠️ 注意：裁剪的是**发给 LLM 的副本**，`messages` 本身仍然完整保留，不丢失历史记录。

---

## 一句话总结

> 完整上下文传递是 LLM "有记忆"的唯一机制，但代价是 Token 随轮数线性增长。
> 真实生产系统中必须做上下文管理（截断/摘要/RAG），本项目作为学习用途暂时忽略这一点是合理的。
