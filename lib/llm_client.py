"""
OpenAI 格式 LLM 调用封装
支持 ernie-5.0-thinking-preview 等推理模型
支持自动重试和 rate limit 处理
"""

import asyncio
import json
import aiohttp
from typing import Optional


class LLMClient:
    """OpenAI 兼容的 LLM 客户端（async）"""

    def __init__(self, base_url: str, api_key: str, model: str,
                 temperature: float = 0.3, max_tokens: int = 65536,
                 extra_body: dict = None):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra_body = extra_body or {}
        self._session: Optional[aiohttp.ClientSession] = None

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                timeout=aiohttp.ClientTimeout(total=600),
            )
        return self._session

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()

    async def chat(self, system: str, user: str,
                   expect_json: bool = False) -> str:
        """调用 chat completion，返回文本内容，支持自动重试"""
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_completion_tokens": self.max_tokens,
            "stream": False,
        }
        if expect_json:
            payload["response_format"] = {"type": "json_object"}

        # merge extra_body (e.g., web_search)
        payload.update(self.extra_body)

        session = await self._get_session()
        url = f"{self.base_url}/chat/completions"

        max_retries = 5
        for attempt in range(max_retries):
            try:
                async with session.post(url, json=payload) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        return data["choices"][0]["message"]["content"]
                    elif resp.status in (429, 403, 503):
                        # Rate limit or server error - back off and retry
                        wait = 5 * (attempt + 1)
                        text = await resp.text()
                        if "频繁" in text or "rate" in text.lower():
                            wait = 10 * (attempt + 1)
                        await asyncio.sleep(wait)
                        continue
                    elif resp.status >= 500:
                        await asyncio.sleep(5 * (attempt + 1))
                        continue
                    else:
                        text = await resp.text()
                        raise RuntimeError(
                            f"LLM API error {resp.status}: {text[:500]}"
                        )
            except (aiohttp.ClientError, asyncio.TimeoutError):
                if attempt < max_retries - 1:
                    await asyncio.sleep(5 * (attempt + 1))
                    continue
                raise

        raise RuntimeError(f"LLM API failed after {max_retries} retries")

    async def chat_json(self, system: str, user: str) -> dict:
        """调用 LLM 并解析 JSON 响应"""
        content = await self.chat(system, user, expect_json=False)
        # 尝试从内容中提取 JSON（部分模型会将 JSON 包在 markdown code block 中）
        content = content.strip()
        if content.startswith("```"):
            # 去掉 markdown code block
            lines = content.split("\n")
            # 找到第一个 ``` 和最后一个 ```
            start = 0
            end = len(lines)
            for i, line in enumerate(lines):
                if line.strip().startswith("```"):
                    if start == 0:
                        start = i + 1
                    else:
                        end = i
                        break
            content = "\n".join(lines[start:end]).strip()

        # 清理可能的 trailing commas 和其他 JSON 不规范内容
        # 先尝试直接解析
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            # 尝试找到 JSON 对象或数组的边界
            import re
            # 找到第一个 { 或 [ 和最后一个 } 或 ]
            for start_char, end_char in [('{', '}'), ('[', ']')]:
                start_idx = content.find(start_char)
                end_idx = content.rfind(end_char)
                if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                    try:
                        return json.loads(content[start_idx:end_idx + 1])
                    except json.JSONDecodeError:
                        continue
            raise
