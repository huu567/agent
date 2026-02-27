"""
Simple ReAct Agent
==================
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🔰 小白指引
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

【整体工作流程】

  用户输入
     ↓
  LLM（DeepSeek）思考 —— 这一步叫 "Thought"
     ↓
  需要工具？→ 调用工具（Action）→ 获取结果（Observation）→ 返回继续思考
     ↓ 不需要
  直接输出最终回答
  
  以上循环最多执行 10 次，避免死循环。这种"思考→行动→观察"的模式
  学术上称为 ReAct（Reasoning + Acting）。

【三大核心概念】

  1. LLM Call（大模型调用）
     - 每次循环都把完整的对话历史（messages）发给 DeepSeek
     - DeepSeek 根据上下文决定：直接回答 or 调用某个工具
     - 代码入口：llm_call()

  2. Tools Call（工具调用）
     - LLM 不能自己执行代码、上网、读文件，需要借助"工具"
     - 本文件注册了 5 个工具（见 TOOLS_REGISTRY）：
         shell_exec  —— 执行任意 Shell 命令（万能，但无安全限制）
         file_read   —— 读取本地文件
         file_write  —— 写入本地文件
         python_exec —— 在子进程里跑 Python 代码（万能，但无安全限制）
         web_fetch   —— 抓取网页内容
     - 代码入口：dispatch_tool_call()

     ⚠️  关于工具"冗余"的常见疑问：
         shell_exec 和 python_exec 几乎是"图灵完备"的——LLM 可以用它们
         间接完成读文件、写文件、上网等一切操作。那为什么还要单独注册
         file_read / file_write / web_fetch？
         原因有三：
           a. 语义清晰：给 LLM 专用工具，它能更稳定、准确地调用，
              不需要自己"想办法"拼凑 Shell/Python 命令。
           b. 可单独限权：可以随时注释掉某个工具来禁用特定能力，
              而 shell_exec/python_exec 一旦开放就几乎无法约束。
           c. 便于扩展：未来可在专用函数里加校验、日志、白名单等逻辑。

  3. Context Engineering（上下文管理）
     - messages 列表保存了完整的对话历史（system / user / assistant / tool）
     - 每轮循环都把最新历史一起发给 LLM，让它"记住"之前发生了什么
     - System Prompt 告诉 LLM 它的角色、可用工具和推理方式
     - 代码入口：build_initial_messages() / SYSTEM_PROMPT

【TOOLS_REGISTRY 的作用】

  TOOLS_REGISTRY 是一个字典，格式为：
      工具名  →  (Python函数,  OpenAI function schema)

  它同时承担两个职责：
    - 对外：把所有 schema 汇总成 TOOLS_SCHEMAS，随请求发给 DeepSeek，
            告诉它"你有哪些工具、每个工具接受什么参数"
    - 对内：LLM 决定调用某工具后，dispatch_tool_call() 从这里找到
            对应的 Python 函数并执行，把结果返回给 LLM

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import os
import json
import subprocess
import textwrap
from typing import Dict, List, Optional, Tuple
from urllib import request as urllib_request, error as urllib_error
from html.parser import HTMLParser
from openai import OpenAI

# ─────────────────────────────────────────────
# 0. 客户端初始化
# ─────────────────────────────────────────────
client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY", "your-api-key-here"),
    base_url="https://api.deepseek.com",
)
MODEL = "deepseek-chat"


# ─────────────────────────────────────────────
# 1. Tools 实现（4 个工具函数）
# ─────────────────────────────────────────────

def shell_exec(command: str) -> str:
    """执行 shell 命令并返回输出。"""
    result = subprocess.run(
        command,
        shell=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    output = result.stdout
    if result.stderr:
        output += f"\n[stderr]\n{result.stderr}"
    return output.strip() or "(no output)"


def file_read(path: str) -> str:
    """读取文件内容。"""
    with open(os.path.expanduser(path), "r", encoding="utf-8") as f:
        return f.read()


def file_write(path: str, content: str) -> str:
    """写入文件内容（自动创建目录）。"""
    full_path = os.path.expanduser(path)
    os.makedirs(os.path.dirname(full_path) or ".", exist_ok=True)
    with open(full_path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"File written: {full_path}"


class _TextExtractor(HTMLParser):
    """简单 HTML → 纯文本提取器，跳过 script/style/head 标签内容。"""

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
    """抓取指定 URL 的网页，返回纯文本内容（自动剥离 HTML 标签，最多 8000 字符）。"""
    try:
        req = urllib_request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; SimpleAgent/1.0)"},
        )
        with urllib_request.urlopen(req, timeout=15) as resp:
            charset = resp.headers.get_content_charset() or "utf-8"
            raw = resp.read().decode(charset, errors="replace")

        # 如果是 HTML，提取纯文本
        if "<html" in raw[:1000].lower():
            extractor = _TextExtractor()
            extractor.feed(raw)
            text = extractor.get_text()
        else:
            text = raw

        # 截断过长内容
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
    """在子进程中执行 Python 代码并返回输出。"""
    result = subprocess.run(
        ["python3", "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
    )
    output = result.stdout
    if result.stderr:
        output += f"\n[stderr]\n{result.stderr}"
    return output.strip() or "(no output)"


# ─────────────────────────────────────────────
# 2. Tools 注册
#    格式：name → (function, OpenAI function schema)
# ─────────────────────────────────────────────

TOOLS_REGISTRY: Dict[str, Tuple] = {
    "shell_exec": (
        shell_exec,
        {
            "type": "function",
            "function": {
                "name": "shell_exec",
                "description": "执行 shell 命令并返回 stdout/stderr 输出。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "要执行的 shell 命令字符串。",
                        }
                    },
                    "required": ["command"],
                },
            },
        },
    ),
    "file_read": (
        file_read,
        {
            "type": "function",
            "function": {
                "name": "file_read",
                "description": "读取指定路径的文件内容并返回字符串。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "文件路径（支持 ~ 展开）。",
                        }
                    },
                    "required": ["path"],
                },
            },
        },
    ),
    "file_write": (
        file_write,
        {
            "type": "function",
            "function": {
                "name": "file_write",
                "description": "将内容写入指定路径的文件（自动创建父目录）。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "目标文件路径（支持 ~ 展开）。",
                        },
                        "content": {
                            "type": "string",
                            "description": "要写入文件的文本内容。",
                        },
                    },
                    "required": ["path", "content"],
                },
            },
        },
    ),
    "python_exec": (
        python_exec,
        {
            "type": "function",
            "function": {
                "name": "python_exec",
                "description": "在子进程中执行 Python 代码并返回输出。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string",
                            "description": "要执行的 Python 代码字符串。",
                        }
                    },
                    "required": ["code"],
                },
            },
        },
    ),
    "web_fetch": (
        web_fetch,
        {
            "type": "function",
            "function": {
                "name": "web_fetch",
                "description": "抓取指定 URL 的网页内容，返回纯文本。适用于查阅在线文档、新闻、公开数据等互联网信息。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {
                            "type": "string",
                            "description": "要抓取的完整 URL，例如 https://example.com。",
                        }
                    },
                    "required": ["url"],
                },
            },
        },
    ),
}

# 供 LLM 调用的 tools 列表（仅含 schema，不含函数引用）
TOOLS_SCHEMAS = [schema for _, schema in TOOLS_REGISTRY.values()]


# ─────────────────────────────────────────────
# 3. Context Engineering
#    System Prompt + messages 列表（OpenAI chat 格式）
# ─────────────────────────────────────────────

SYSTEM_PROMPT = textwrap.dedent("""
    You are a helpful AI assistant with the ability to use tools.

    Available tools:
    - shell_exec  : run shell commands
    - file_read   : read file contents
    - file_write  : write content to a file
    - python_exec : execute Python code in a subprocess
    - web_fetch   : fetch a URL and return its text content (for internet data)

    Reasoning approach (ReAct):
    1. **Thought** – Analyze the task and decide what to do next.
    2. **Action**  – Call a tool if needed.
    3. **Observation** – Observe the tool result.
    4. Repeat until you can provide a final answer.

    Always think step-by-step before calling a tool.
    When you have enough information, respond directly to the user.
""").strip()


def build_initial_messages() -> List[Dict]:
    """返回只含系统提示词的初始 messages 列表。"""
    return [{"role": "system", "content": SYSTEM_PROMPT}]


# ─────────────────────────────────────────────
# 4. LLM Call
# ─────────────────────────────────────────────

def llm_call(messages: List[Dict]) -> object:
    """向 DeepSeek 发起同步非流式请求，返回 response message 对象。"""
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=TOOLS_SCHEMAS,
        tool_choice="auto",
    )
    return response.choices[0].message


# ─────────────────────────────────────────────
# 5. Tool Dispatch
# ─────────────────────────────────────────────

def dispatch_tool_call(tool_call) -> str:
    """根据 LLM 返回的 tool_call 找到对应函数并执行，返回结果字符串。"""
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
# 6. Agent 主循环（ReAct Loop）
# ─────────────────────────────────────────────

def run_agent(user_input: str, messages: Optional[List[Dict]] = None) -> str:
    """
    执行一轮 Agent 推理循环。

    Args:
        user_input: 用户的自然语言请求。
        messages  : 可复用的会话历史（None 时新建会话）。

    Returns:
        最终的文本回复。
    """
    if messages is None:
        messages = build_initial_messages()

    # 追加用户消息
    messages.append({"role": "user", "content": user_input})
    print(f"\n[User] {user_input}")

    max_iterations = 10  # 防止死循环
    for iteration in range(1, max_iterations + 1):
        print(f"\n[Iteration {iteration}] Calling LLM ...")
        # 调试：打印当前传递给 LLM 的完整上下文（确认累积情况）
        print(f"  [DEBUG] messages({len(messages)}条): {json.dumps([{'role':m['role'] if isinstance(m,dict) else m.role, 'content_len': len(str(m.get('content','') if isinstance(m,dict) else (m.content or '')))} for m in messages], ensure_ascii=False)}")
        assistant_msg = llm_call(messages)

        # 将助手回复追加到 messages（保持上下文）
        messages.append(assistant_msg)

        # ── 情形 A：助手想调用工具 ──────────────────────
        if assistant_msg.tool_calls:
            for tool_call in assistant_msg.tool_calls:
                result = dispatch_tool_call(tool_call)
                # 将工具结果以 "tool" 角色追加到 messages
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                })
            # 继续循环，让 LLM 消化工具结果
            continue

        # ── 情形 B：助手给出最终回复 ─────────────────────
        final_answer = assistant_msg.content or ""
        print(f"\n[Agent] {final_answer}")
        return final_answer

    return "[Error] Max iterations reached without a final answer."


# ─────────────────────────────────────────────
# 7. 交互式 CLI（多轮对话）
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Simple ReAct Agent  (DeepSeek + OpenAI SDK)")
    print("  输入 'exit' 或 'quit' 退出")
    print("=" * 60)

    # 共享同一个 messages 列表，实现多轮对话
    messages = build_initial_messages()

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            print("Bye!")
            break

        run_agent(user_input, messages)


if __name__ == "__main__":
    main()
