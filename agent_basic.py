"""
Simple ReAct Agent —— 初级版
==============================
在入门版（agent.py）基础上新增三项能力：

  1. 滑动窗口（Sliding Window）
       只把最近 MAX_CONTEXT_MESSAGES 条消息发给 LLM，
       避免随对话轮数增加 token 无限膨胀。

  2. Token 用量追踪
       每次 LLM 调用后，从 response.usage 读取 input/output token 数，
       并在会话结束时打印总用量，帮助掌握成本。

  3. LLM 调用重试（指数退避）
       遇到限流（RateLimitError）或网络波动（APIConnectionError）时，
       按 2¹、2²、2³ 秒自动重试，最多 MAX_RETRIES 次。

与入门版的核心差异：
  入门版：每次把全部 messages 原样发出 → token 线性增长，无容错
  初级版：裁剪 messages + 统计 token + 失败重试 → 更健壮、可观测
"""

import os
import json
import subprocess
import textwrap
import time
import random
from typing import Dict, List, Optional, Tuple
from urllib import request as urllib_request, error as urllib_error
from html.parser import HTMLParser
from openai import OpenAI, RateLimitError, APIConnectionError

# ─────────────────────────────────────────────
# 0. 客户端 & 配置
# ─────────────────────────────────────────────
client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY", "your-api-key-here"),
    base_url="https://api.deepseek.com",
)
MODEL = "deepseek-chat"

MAX_CONTEXT_MESSAGES = 20   # 【新增】滑动窗口：最多保留多少条非 system 消息
MAX_RETRIES = 3             # 【新增】LLM 调用失败最大重试次数

# ─────────────────────────────────────────────
# 【新增】Token 用量统计（全局累计）
# ─────────────────────────────────────────────
token_usage: Dict[str, int] = {"input": 0, "output": 0, "calls": 0}


# ─────────────────────────────────────────────
# 1. Tools 实现（与入门版相同）
# ─────────────────────────────────────────────

def shell_exec(command: str) -> str:
    result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=30)
    output = result.stdout
    if result.stderr:
        output += f"\n[stderr]\n{result.stderr}"
    return output.strip() or "(no output)"


def file_read(path: str) -> str:
    with open(os.path.expanduser(path), "r", encoding="utf-8") as f:
        return f.read()


def file_write(path: str, content: str) -> str:
    full_path = os.path.expanduser(path)
    os.makedirs(os.path.dirname(full_path) or ".", exist_ok=True)
    with open(full_path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"File written: {full_path}"


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self._texts: List[str] = []
        self._skip_tags = {"script", "style", "head"}
        self._skip = False

    def handle_starttag(self, tag, attrs):
        if tag in self._skip_tags:
            self._skip = True

    def handle_endtag(self, tag):
        if tag in self._skip_tags:
            self._skip = False

    def handle_data(self, data):
        if not self._skip:
            text = data.strip()
            if text:
                self._texts.append(text)

    def get_text(self) -> str:
        return "\n".join(self._texts)


def web_fetch(url: str) -> str:
    try:
        req = urllib_request.Request(
            url, headers={"User-Agent": "Mozilla/5.0 (compatible; SimpleAgent/1.0)"}
        )
        with urllib_request.urlopen(req, timeout=15) as resp:
            charset = resp.headers.get_content_charset() or "utf-8"
            raw = resp.read().decode(charset, errors="replace")
        if "<html" in raw[:1000].lower():
            extractor = _TextExtractor()
            extractor.feed(raw)
            text = extractor.get_text()
        else:
            text = raw
        max_len = 8000
        if len(text) > max_len:
            text = text[:max_len] + f"\n...(内容已截断，原始长度 {len(text)} 字符)"
        return text or "(页面无可读文本)"
    except urllib_error.HTTPError as e:
        return f"[Error] HTTP {e.code}: {e.reason}"
    except urllib_error.URLError as e:
        return f"[Error] URL 错误: {e.reason}"
    except Exception as e:
        return f"[Error] {type(e).__name__}: {e}"


def python_exec(code: str) -> str:
    result = subprocess.run(
        ["python3", "-c", code], capture_output=True, text=True, timeout=30
    )
    output = result.stdout
    if result.stderr:
        output += f"\n[stderr]\n{result.stderr}"
    return output.strip() or "(no output)"


# ─────────────────────────────────────────────
# 2. Tools 注册
# ─────────────────────────────────────────────
TOOLS_REGISTRY: Dict[str, Tuple] = {
    "shell_exec": (shell_exec, {"type": "function", "function": {"name": "shell_exec", "description": "执行 shell 命令并返回 stdout/stderr 输出。", "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "要执行的 shell 命令字符串。"}}, "required": ["command"]}}}),
    "file_read":  (file_read,  {"type": "function", "function": {"name": "file_read",  "description": "读取指定路径的文件内容并返回字符串。",       "parameters": {"type": "object", "properties": {"path":    {"type": "string", "description": "文件路径（支持 ~ 展开）。"}},              "required": ["path"]}}}),
    "file_write": (file_write, {"type": "function", "function": {"name": "file_write", "description": "将内容写入指定路径的文件（自动创建父目录）。", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},                               "required": ["path", "content"]}}}),
    "python_exec":(python_exec,{"type": "function", "function": {"name": "python_exec","description": "在子进程中执行 Python 代码并返回输出。",       "parameters": {"type": "object", "properties": {"code":    {"type": "string", "description": "要执行的 Python 代码字符串。"}},        "required": ["code"]}}}),
    "web_fetch":  (web_fetch,  {"type": "function", "function": {"name": "web_fetch",  "description": "抓取指定 URL 的网页内容，返回纯文本。",         "parameters": {"type": "object", "properties": {"url":     {"type": "string", "description": "要抓取的完整 URL。"}},                   "required": ["url"]}}}),
}
TOOLS_SCHEMAS = [schema for _, schema in TOOLS_REGISTRY.values()]


# ─────────────────────────────────────────────
# 3. Context Engineering
# ─────────────────────────────────────────────
SYSTEM_PROMPT = textwrap.dedent("""
    You are a helpful AI assistant with the ability to use tools.
    Available tools: shell_exec, file_read, file_write, python_exec, web_fetch.
    ReAct approach: Thought → Action → Observation → repeat → Final Answer.
    Always think step-by-step before calling a tool.
""").strip()


def build_initial_messages() -> List[Dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT}]


# ─────────────────────────────────────────────
# 【新增】4. 滑动窗口：裁剪过长上下文
# ─────────────────────────────────────────────

def _role(m) -> str:
    """兼容 dict 和 OpenAI message 对象两种格式取 role。"""
    return m["role"] if isinstance(m, dict) else m.role


def trim_messages(messages: List, max_turns: int = MAX_CONTEXT_MESSAGES) -> List:
    """
    保留 system prompt + 最近 max_turns 条非 system 消息。

    注意：这里返回的是裁剪后的副本，原始 messages 列表不受影响，
    历史记录完整保留，只是不再全部发给 LLM。
    """
    system_msgs = [m for m in messages if _role(m) == "system"]
    other_msgs  = [m for m in messages if _role(m) != "system"]

    if len(other_msgs) > max_turns:
        dropped = len(other_msgs) - max_turns
        print(f"  [Window] 上下文裁剪：丢弃最早 {dropped} 条，保留最近 {max_turns} 条")

    return system_msgs + other_msgs[-max_turns:]


# ─────────────────────────────────────────────
# 【新增】5. LLM Call（含重试 + token 统计）
# ─────────────────────────────────────────────

def llm_call(messages: List) -> object:
    """
    发起 LLM 调用，包含：
      - 滑动窗口裁剪（只发最近 MAX_CONTEXT_MESSAGES 条）
      - 指数退避重试（RateLimitError / APIConnectionError）
      - token 用量累计统计
    """
    trimmed = trim_messages(messages)

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=trimmed,
                tools=TOOLS_SCHEMAS,
                tool_choice="auto",
            )

            # ── Token 统计 ──────────────────────────────
            if response.usage:
                u = response.usage
                token_usage["input"]  += u.prompt_tokens
                token_usage["output"] += u.completion_tokens
                token_usage["calls"]  += 1
                print(
                    f"  [Token] 本次 in={u.prompt_tokens:,} out={u.completion_tokens:,} │ "
                    f"累计 in={token_usage['input']:,} out={token_usage['output']:,} "
                    f"calls={token_usage['calls']}"
                )

            return response.choices[0].message

        except (RateLimitError, APIConnectionError) as e:
            if attempt == MAX_RETRIES:
                raise
            wait = (2 ** attempt) + random.uniform(0, 1)
            print(f"  [Retry] 第 {attempt} 次失败 ({type(e).__name__})，{wait:.1f}s 后重试...")
            time.sleep(wait)


# ─────────────────────────────────────────────
# 6. Tool Dispatch（与入门版相同）
# ─────────────────────────────────────────────

def dispatch_tool_call(tool_call) -> str:
    name = tool_call.function.name
    args = json.loads(tool_call.function.arguments)
    if name not in TOOLS_REGISTRY:
        return f"[Error] Unknown tool: {name}"
    func, _ = TOOLS_REGISTRY[name]
    print(f"  → Tool call : {name}({json.dumps(args, ensure_ascii=False)})")
    try:
        result = func(**args)
    except Exception as e:
        result = f"[Error] {type(e).__name__}: {e}"
    print(f"  ← Tool result: {str(result)[:200]}")
    return result


# ─────────────────────────────────────────────
# 7. Agent 主循环
# ─────────────────────────────────────────────

def run_agent(user_input: str, messages: Optional[List[Dict]] = None) -> str:
    if messages is None:
        messages = build_initial_messages()

    messages.append({"role": "user", "content": user_input})
    print(f"\n[User] {user_input}")

    for iteration in range(1, 11):
        print(f"\n[Iteration {iteration}] Calling LLM ... (history={len(messages)} msgs)")
        assistant_msg = llm_call(messages)
        messages.append(assistant_msg)

        if assistant_msg.tool_calls:
            for tool_call in assistant_msg.tool_calls:
                result = dispatch_tool_call(tool_call)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                })
            continue

        final_answer = assistant_msg.content or ""
        print(f"\n[Agent] {final_answer}")
        return final_answer

    return "[Error] Max iterations reached."


# ─────────────────────────────────────────────
# 8. 交互式 CLI
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Simple ReAct Agent  —— 初级版")
    print("  新增：滑动窗口 | Token 追踪 | LLM 重试")
    print("  输入 'exit' 退出，'token' 查看用量统计")
    print("=" * 60)

    messages = build_initial_messages()

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            break
        if user_input.lower() == "token":
            total = token_usage["input"] + token_usage["output"]
            print(
                f"\n[Token Stats]\n"
                f"  调用次数 : {token_usage['calls']}\n"
                f"  输入     : {token_usage['input']:,} tokens\n"
                f"  输出     : {token_usage['output']:,} tokens\n"
                f"  合计     : {total:,} tokens"
            )
            continue

        run_agent(user_input, messages)

    # 退出时打印 token 汇总
    total = token_usage["input"] + token_usage["output"]
    print(
        f"\n{'='*60}\n[会话 Token 汇总]\n"
        f"  调用 {token_usage['calls']} 次 │ "
        f"输入 {token_usage['input']:,} │ 输出 {token_usage['output']:,} │ 合计 {total:,}\n"
        f"{'='*60}\nBye!"
    )


if __name__ == "__main__":
    main()
