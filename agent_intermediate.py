"""
Simple ReAct Agent —— 中级版
==============================
在初级版（agent_basic.py）基础上新增三项能力：

  1. Plan-and-Execute（规划 + 执行分离）
       执行任务前，先让 LLM 生成一份步骤计划（不调工具），
       再把计划注入上下文，指引后续 ReAct 循环有条不紊地执行。
       好处：LLM 思路更清晰，减少"走弯路"的工具调用。

  2. 摘要压缩记忆（Summarization Memory）
       当历史消息超过阈值时，让 LLM 把旧消息压缩成一段摘要，
       用摘要替换原始多条消息，在节省 token 的同时保留关键信息。
       比滑动窗口更优雅：不是"遗忘"，而是"提炼"。

  3. 并行工具调用（Parallel Tool Execution）
       LLM 有时会在一次回复中同时请求多个工具（如同时查两个网页）。
       入门/初级版是串行执行的，中级版用 ThreadPoolExecutor 并发执行，
       显著减少等待时间。

三个版本的演进对比：
  入门版：全量 context → LLM → 串行工具 → 回答
  初级版：裁剪 context + token 统计 + 重试 → 更健壮
  中级版：先规划 + 摘要记忆 + 并行工具    → 更智能、更高效
"""

import os
import json
import subprocess
import textwrap
import time
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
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

MAX_CONTEXT_MESSAGES = 30   # 触发摘要压缩的阈值（非 system 消息数量）
SUMMARIZE_KEEP       = 10   # 摘要后保留最近多少条原始消息
MAX_RETRIES          = 3

token_usage: Dict[str, int] = {"input": 0, "output": 0, "calls": 0}


# ─────────────────────────────────────────────
# 1. Tools 实现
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
    "shell_exec": (shell_exec, {"type": "function", "function": {"name": "shell_exec", "description": "执行 shell 命令并返回 stdout/stderr 输出。", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}),
    "file_read":  (file_read,  {"type": "function", "function": {"name": "file_read",  "description": "读取指定路径的文件内容。",                     "parameters": {"type": "object", "properties": {"path":    {"type": "string"}}, "required": ["path"]}}}),
    "file_write": (file_write, {"type": "function", "function": {"name": "file_write", "description": "将内容写入指定路径的文件。",                   "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}}),
    "python_exec":(python_exec,{"type": "function", "function": {"name": "python_exec","description": "在子进程中执行 Python 代码并返回输出。",       "parameters": {"type": "object", "properties": {"code":    {"type": "string"}}, "required": ["code"]}}}),
    "web_fetch":  (web_fetch,  {"type": "function", "function": {"name": "web_fetch",  "description": "抓取指定 URL 的网页内容，返回纯文本。",         "parameters": {"type": "object", "properties": {"url":     {"type": "string"}}, "required": ["url"]}}}),
}
TOOLS_SCHEMAS = [schema for _, schema in TOOLS_REGISTRY.values()]


# ─────────────────────────────────────────────
# 3. Context Engineering
# ─────────────────────────────────────────────
SYSTEM_PROMPT = textwrap.dedent("""
    You are a helpful AI assistant with the ability to use tools.
    Available tools: shell_exec, file_read, file_write, python_exec, web_fetch.
    ReAct approach: Thought → Action → Observation → repeat → Final Answer.
    When given a plan, follow it step by step. Think before acting.
""").strip()


def build_initial_messages() -> List[Dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT}]


def _role(m) -> str:
    return m["role"] if isinstance(m, dict) else m.role


def _content(m) -> str:
    if isinstance(m, dict):
        return str(m.get("content") or "")
    return str(m.content or "")


# ─────────────────────────────────────────────
# 【新增】4. 摘要压缩记忆
# ─────────────────────────────────────────────

def maybe_summarize(messages: List) -> List:
    """
    当非 system 消息超过 MAX_CONTEXT_MESSAGES 时，触发摘要压缩：
      - 取"较旧的那一半"消息，让 LLM 提炼成一段摘要
      - 用一条 assistant 摘要消息替换它们
      - 保留最近 SUMMARIZE_KEEP 条原始消息不压缩（保持近期精度）

    流程示意：
      压缩前：[sys] [old1][old2]...[oldN] [recent1]...[recent10]
      压缩后：[sys] [摘要：old1~oldN的关键信息] [recent1]...[recent10]
    """
    system_msgs = [m for m in messages if _role(m) == "system"]
    other_msgs  = [m for m in messages if _role(m) != "system"]

    if len(other_msgs) <= MAX_CONTEXT_MESSAGES:
        return messages  # 未超阈值，不处理

    # 分成"要压缩的旧消息"和"要保留的近期消息"
    keep_recent  = other_msgs[-SUMMARIZE_KEEP:]
    to_summarize = other_msgs[:-SUMMARIZE_KEEP]

    print(f"\n  [Memory] 历史 {len(other_msgs)} 条超出阈值，压缩最早 {len(to_summarize)} 条为摘要...")

    # 把旧消息格式化成文本，请 LLM 摘要
    history_text = "\n".join(
        f"{_role(m).upper()}: {_content(m)[:300]}" for m in to_summarize
    )
    summary_prompt = (
        "请将以下对话历史压缩为一段简洁摘要（200字以内），"
        "重点保留：用户目标、已完成的操作、关键数据和结论。\n\n"
        + history_text
    )

    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": summary_prompt}],
        )
        summary_text = resp.choices[0].message.content or "(摘要生成失败)"
        print(f"  [Memory] 摘要：{summary_text[:100]}...")
    except Exception as e:
        summary_text = f"(摘要生成出错: {e})"

    # 用摘要替换旧消息
    summary_msg = {"role": "assistant", "content": f"【历史摘要】\n{summary_text}"}
    return system_msgs + [summary_msg] + keep_recent


# ─────────────────────────────────────────────
# 5. LLM Call（含重试 + token 统计）
# ─────────────────────────────────────────────

def llm_call(messages: List, use_tools: bool = True) -> object:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            kwargs = dict(model=MODEL, messages=messages)
            if use_tools:
                kwargs["tools"] = TOOLS_SCHEMAS
                kwargs["tool_choice"] = "auto"

            response = client.chat.completions.create(**kwargs)

            if response.usage:
                u = response.usage
                token_usage["input"]  += u.prompt_tokens
                token_usage["output"] += u.completion_tokens
                token_usage["calls"]  += 1
                print(
                    f"  [Token] 本次 in={u.prompt_tokens:,} out={u.completion_tokens:,} │ "
                    f"累计 in={token_usage['input']:,} out={token_usage['output']:,}"
                )
            return response.choices[0].message

        except (RateLimitError, APIConnectionError) as e:
            if attempt == MAX_RETRIES:
                raise
            wait = (2 ** attempt) + random.uniform(0, 1)
            print(f"  [Retry] 第 {attempt} 次失败，{wait:.1f}s 后重试...")
            time.sleep(wait)


# ─────────────────────────────────────────────
# 【新增】6. 并行工具调用
# ─────────────────────────────────────────────

def dispatch_tool_calls_parallel(tool_calls) -> List[Dict]:
    """
    并发执行 LLM 返回的多个工具调用，返回所有工具结果（顺序与 tool_calls 一致）。

    串行 vs 并行示例（假设每个工具耗时 2 秒）：
      串行：web_fetch(A) → 2s → web_fetch(B) → 2s  →  总计 4s
      并行：web_fetch(A) ┐                           →  总计 ~2s
            web_fetch(B) ┘  同时执行
    """
    def run_one(tool_call):
        name = tool_call.function.name
        args = json.loads(tool_call.function.arguments)
        if name not in TOOLS_REGISTRY:
            return tool_call.id, f"[Error] Unknown tool: {name}"
        func, _ = TOOLS_REGISTRY[name]
        print(f"  → [并行] Tool call : {name}({json.dumps(args, ensure_ascii=False)})")
        try:
            result = func(**args)
        except Exception as e:
            result = f"[Error] {type(e).__name__}: {e}"
        print(f"  ← [并行] Tool result ({name}): {str(result)[:150]}")
        return tool_call.id, result

    # 用线程池并发执行所有工具调用
    id_to_result: Dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=len(tool_calls)) as executor:
        futures = {executor.submit(run_one, tc): tc for tc in tool_calls}
        for future in as_completed(futures):
            call_id, result = future.result()
            id_to_result[call_id] = result

    # 按原始顺序组装 tool 消息
    return [
        {"role": "tool", "tool_call_id": tc.id, "content": id_to_result[tc.id]}
        for tc in tool_calls
    ]


# ─────────────────────────────────────────────
# 【新增】7. Plan-and-Execute：规划阶段
# ─────────────────────────────────────────────

def make_plan(user_input: str, messages: List) -> str:
    """
    规划阶段：不传 tools，强制 LLM 输出纯文字的步骤计划。

    为什么要先规划？
      直接进入 ReAct 循环时，LLM 可能"走一步看一步"，容易调用冗余工具。
      先让它思考全局，生成有序计划，执行阶段会更高效、准确。
    """
    print("\n[Plan] 生成执行计划（不调用工具）...")
    planning_messages = messages + [{
        "role": "user",
        "content": (
            f"任务：{user_input}\n\n"
            "请列出解决这个任务的步骤计划（只列步骤编号和说明，不要执行，不要调用工具）："
        )
    }]
    msg = llm_call(planning_messages, use_tools=False)
    plan_text = msg.content or "(计划生成失败)"
    print(f"\n[Plan]\n{plan_text}\n")
    return plan_text


# ─────────────────────────────────────────────
# 8. Agent 主循环（Plan → Execute）
# ─────────────────────────────────────────────

def run_agent(user_input: str, messages: Optional[List[Dict]] = None) -> str:
    """
    完整流程：
      ① 摘要压缩（若历史过长）
      ② 规划阶段：让 LLM 生成步骤计划
      ③ 执行阶段：ReAct 循环，按计划用工具完成任务
    """
    if messages is None:
        messages = build_initial_messages()

    # ── ① 摘要压缩 ──────────────────────────────
    messages[:] = maybe_summarize(messages)

    # ── ② 规划阶段 ──────────────────────────────
    plan_text = make_plan(user_input, messages)

    # 将用户问题 + 计划一并追加到 messages
    messages.append({"role": "user", "content": user_input})
    messages.append({
        "role": "assistant",
        "content": f"【执行计划】\n{plan_text}\n\n现在我将按计划逐步执行："
    })
    print(f"\n[User] {user_input}")

    # ── ③ 执行阶段（ReAct 循环）─────────────────
    for iteration in range(1, 11):
        print(f"\n[Iteration {iteration}] Calling LLM ... (history={len(messages)} msgs)")
        assistant_msg = llm_call(messages)
        messages.append(assistant_msg)

        if assistant_msg.tool_calls:
            n = len(assistant_msg.tool_calls)
            print(f"  [Tools] 本次需调用 {n} 个工具，{'并行' if n > 1 else '串行'}执行...")

            # ── 并行执行所有工具调用 ──────────────
            tool_results = dispatch_tool_calls_parallel(assistant_msg.tool_calls)
            messages.extend(tool_results)
            continue

        final_answer = assistant_msg.content or ""
        print(f"\n[Agent] {final_answer}")
        return final_answer

    return "[Error] Max iterations reached."


# ─────────────────────────────────────────────
# 9. 交互式 CLI
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Simple ReAct Agent  —— 中级版")
    print("  新增：Plan-Execute | 摘要记忆 | 并行工具")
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

    total = token_usage["input"] + token_usage["output"]
    print(
        f"\n{'='*60}\n[会话 Token 汇总]\n"
        f"  调用 {token_usage['calls']} 次 │ "
        f"输入 {token_usage['input']:,} │ 输出 {token_usage['output']:,} │ 合计 {total:,}\n"
        f"{'='*60}\nBye!"
    )


if __name__ == "__main__":
    main()
