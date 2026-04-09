"""通用工具函数"""

import json
import os
import re
import yaml
from pathlib import Path


def load_config(config_path: str) -> dict:
    """加载 YAML 配置文件"""
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


_ENV_PATTERN = re.compile(r'\$\{(\w+)\}')


def _resolve_env(obj):
    """递归替换 ${VAR} 占位符为环境变量值"""
    if isinstance(obj, str):
        return _ENV_PATTERN.sub(lambda m: os.environ.get(m.group(1), m.group(0)), obj)
    elif isinstance(obj, dict):
        return {k: _resolve_env(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_resolve_env(v) for v in obj]
    return obj


def load_config_with_env(config_path: str) -> dict:
    """加载 YAML 配置文件并解析 ${ENV_VAR} 占位符"""
    cfg = load_config(config_path)
    return _resolve_env(cfg)


def load_papers(papers_json: str) -> list[dict]:
    """加载论文列表 JSON"""
    with open(papers_json, encoding="utf-8") as f:
        data = json.load(f)
    return data.get("papers", [])


def load_summaries(summaries_dir: str) -> list[dict]:
    """加载所有摘要 JSON"""
    summaries = []
    for f in Path(summaries_dir).glob("*.json"):
        with open(f, encoding="utf-8") as fh:
            summaries.append(json.load(fh))
    return summaries


def sanitize_filename(name: str, max_len: int = 200) -> str:
    """清理文件名中的非法字符"""
    clean = re.sub(r'[\\/:*?"<>|]', "_", name)
    clean = clean.strip(". ")
    return clean[:max_len]


def get_md_path(paper_id: str, md_dir: Path) -> Path:
    """获取论文 MD 文件路径，支持文件名包含标题的情况"""
    safe_id = paper_id.replace("/", "_")
    # 先尝试精确匹配
    exact = md_dir / f"{safe_id}.md"
    if exact.exists():
        return exact
    # 再尝试以 safe_id 开头的文件
    matches = list(md_dir.glob(f"{safe_id}*.md"))
    if matches:
        return matches[0]
    # 处理 arxiv ID 格式差异: 2604.01621v1 -> 2604.01621_v1
    alt_id = re.sub(r'v(\d+)$', r'_v\1', safe_id)
    if alt_id != safe_id:
        matches = list(md_dir.glob(f"{alt_id}*.md"))
        if matches:
            return matches[0]
    # 返回默认路径（可能不存在）
    return exact


def get_summary_path(paper_id: str, summaries_dir: Path) -> Path:
    """获取摘要 JSON 文件路径"""
    safe_id = paper_id.replace("/", "_")
    return summaries_dir / f"{safe_id}.json"


def ensure_dir(path: Path):
    """确保目录存在"""
    path.mkdir(parents=True, exist_ok=True)
