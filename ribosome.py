"""
核糖体 — LLM API 适配器
========================
生物核糖体把 mRNA 翻译成蛋白质。
这个核糖体把 prompt 翻译成 response。

用法:
    1. 在 main.py 顶部填写 API_KEY 和 MODE
    2. 运行 python main.py --demo
    3. 核糖体会自动把 Agent 的内部 prompt 发给真实 LLM

支持的后端:
    "simulated"  — 不需要 API，纯模拟，默认
    "openai"     — OpenAI GPT (需要 API Key)
    "anthropic"  — Anthropic Claude (需要 API Key)
    "ollama"     — 本地 Ollama (不需要 API Key)
"""

import json
import urllib.request
import urllib.error
from typing import Optional


# ══════════════════════════════════════════════════════════════
#  构建核糖体 executor (给 agent.execute_task 用)
# ══════════════════════════════════════════════════════════════

def build_executor(mode: str,
                   openai_key: str = "",
                   openai_model: str = "gpt-4o-mini",
                   openai_base_url: str = "https://api.openai.com/v1",
                   anthropic_key: str = "",
                   anthropic_model: str = "claude-haiku-4-5-20251001",
                   ollama_model: str = "llama3.2:3b",
                   ollama_url: str = "http://localhost:11434"):
    """
    返回一个 executor 函数，签名: executor(prompt, **kwargs) -> str
    把这个函数传给 agent.execute_task(task, executor=executor)
    """

    if mode == "openai":
        def openai_executor(prompt: str, temperature: float = 0.7,
                            max_tokens: int = 512, **kwargs) -> str:
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {openai_key}",
            }
            body = json.dumps({
                "model": openai_model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"{openai_base_url}/chat/completions",
                data=body, headers=headers, method="POST"
            )
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    return data["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as e:
                return f"[OpenAI Error {e.code}] {e.read().decode()}"
            except Exception as e:
                return f"[OpenAI Error] {e}"
        return openai_executor

    elif mode == "anthropic":
        def anthropic_executor(prompt: str, temperature: float = 0.7,
                                max_tokens: int = 512, **kwargs) -> str:
            headers = {
                "Content-Type": "application/json",
                "x-api-key": anthropic_key,
                "anthropic-version": "2023-06-01",
            }
            body = json.dumps({
                "model": anthropic_model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}],
            }).encode("utf-8")
            req = urllib.request.Request(
                "https://api.anthropic.com/v1/messages",
                data=body, headers=headers, method="POST"
            )
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    return data["content"][0]["text"]
            except urllib.error.HTTPError as e:
                return f"[Anthropic Error {e.code}] {e.read().decode()}"
            except Exception as e:
                return f"[Anthropic Error] {e}"
        return anthropic_executor

    elif mode == "ollama":
        def ollama_executor(prompt: str, temperature: float = 0.7,
                            max_tokens: int = 512, **kwargs) -> str:
            body = json.dumps({
                "model": ollama_model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens,
                },
            }).encode("utf-8")
            req = urllib.request.Request(
                f"{ollama_url}/api/generate",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST"
            )
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    return data.get("response", "")
            except Exception as e:
                return f"[Ollama Error] {e}"
        return ollama_executor

    else:
        # Simulated — 返回 None，让 agent 用内置的模拟核糖体
        return None
