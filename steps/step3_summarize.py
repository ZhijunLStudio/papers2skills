"""
Step 3: Markdown -> Per-Paper Concise Summary JSON
Extracts structured technical details from each paper (data strategies, training params, etc.)
Output is concise (~500 words max per paper) focusing on actionable, reproducible details.
"""

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from lib.llm_client import LLMClient
from lib.utils import load_config, load_papers, ensure_dir, get_summary_path, get_md_path


async def _summarize_one(
    llm: LLMClient,
    paper: dict,
    md_path: Path,
    summaries_dir: Path,
    prompt_cfg: dict,
    semaphore: asyncio.Semaphore,
    stats: dict,
):
    paper_id = paper["id"]
    summary_path = get_summary_path(paper_id, summaries_dir)

    # Already processed -> skip
    if summary_path.exists() and summary_path.stat().st_size > 10:
        stats["skipped"] += 1
        return

    if not md_path.exists():
        stats["failed"] += 1
        stats["failed_ids"].append(paper_id)
        return

    md_content = md_path.read_text(encoding="utf-8")

    # Skip placeholder content
    if "TODO" in md_content and len(md_content) < 200:
        stats["skipped"] += 1
        return

    # Truncate to keep within context limits (~30K chars is safe for 64K token models)
    max_chars = 30000
    if len(md_content) > max_chars:
        md_content = md_content[:max_chars] + "\n\n[Content truncated...]"

    system_prompt = prompt_cfg["system"]
    user_prompt = prompt_cfg["user"].replace("{paper_content}", md_content)

    async with semaphore:
        try:
            raw = await llm.chat(system_prompt, user_prompt)
            result = _parse_json_response(raw)

            # Add paper metadata
            result["paper_id"] = paper_id
            result["title"] = paper.get("title", "")
            result["arxiv_url"] = paper.get("arxiv_url", "")

            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)

            stats["ok"] += 1
            done = stats["ok"] + stats["skipped"] + stats["failed"]
            title_short = paper.get('title', '')[:50]
            print(f"  [{done}/{stats['total']}] OK  {paper_id}  {title_short}")
        except Exception as e:
            stats["failed"] += 1
            stats["failed_ids"].append(paper_id)
            done = stats["ok"] + stats["skipped"] + stats["failed"]
            print(f"  [{done}/{stats['total']}] ERROR  {paper_id}: {str(e)[:200]}")


def _parse_json_response(text: str) -> dict:
    """Parse JSON from LLM response, handling markdown code blocks and extra text"""
    text = text.strip()

    # Strip markdown code blocks
    if "```" in text:
        lines = text.split("\n")
        start = 0
        end = len(lines)
        for i, line in enumerate(lines):
            if line.strip().startswith("```"):
                if start == 0 and i == 0:
                    start = 1
                elif start == 0:
                    start = i + 1
                else:
                    end = i
                    break
        text = "\n".join(lines[start:end]).strip()

    # Try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Find JSON object boundaries
    start_idx = text.find("{")
    end_idx = text.rfind("}")
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        return json.loads(text[start_idx:end_idx + 1])

    raise ValueError(f"Could not parse JSON from response: {text[:200]}")


async def run(config: dict, prompts: dict = None):
    output_dir = Path(config["output_dir"])
    papers_file = output_dir / "papers.json"
    md_dir = output_dir / "mds"
    summaries_dir = output_dir / "summaries"
    ensure_dir(summaries_dir)

    llm_cfg = config.get("llm", {})
    if not llm_cfg.get("base_url") or not llm_cfg.get("model"):
        print("ERROR: LLM config (base_url, model) not set in pipeline.yaml")
        return summaries_dir

    llm = LLMClient(
        base_url=llm_cfg["base_url"],
        api_key=llm_cfg.get("api_key", ""),
        model=llm_cfg["model"],
        temperature=llm_cfg.get("temperature", 0.3),
        max_tokens=llm_cfg.get("max_tokens", 65536),
        extra_body=llm_cfg.get("extra_body"),
    )

    papers = load_papers(str(papers_file))
    prompt_cfg = (prompts or {}).get("step3_summarize") or _default_prompt()

    max_concurrent = llm_cfg.get("max_concurrent", 3)
    semaphore = asyncio.Semaphore(max_concurrent)

    print(f"=== Step 3: Summarize Papers ===")
    print(f"Papers: {len(papers)}, LLM: {llm_cfg['model']}")
    print(f"Concurrency: {max_concurrent}")
    print(f"Output: {summaries_dir}/")

    existing = len(list(summaries_dir.glob("*.json")))
    if existing > 0:
        print(f"Already summarized: {existing}")

    stats = {"total": len(papers), "ok": 0, "skipped": 0, "failed": 0, "failed_ids": []}

    tasks = []
    for paper in papers:
        paper_id = paper["id"]
        md_path = get_md_path(paper_id, md_dir)
        tasks.append(_summarize_one(llm, paper, md_path, summaries_dir, prompt_cfg, semaphore, stats))

    await asyncio.gather(*tasks, return_exceptions=True)
    await llm.close()

    print(f"\n=== Step 3 Done ===")
    print(f"Summarized: {stats['ok']}, Skipped: {stats['skipped']}, Failed: {stats['failed']}")

    if stats["failed_ids"]:
        fail_path = output_dir / "summarize_failed.txt"
        fail_path.write_text("\n".join(stats["failed_ids"]))

    return summaries_dir


def _default_prompt():
    return {
        "system": "Extract concise technical details from paper. Output JSON only.",
        "user": "Extract: data_strategies, training_strategies, training_params, architecture_innovations, key_findings. Paper:\n{paper_content}",
    }


if __name__ == "__main__":
    cfg = load_config("config/pipeline.yaml")
    cfg["output_dir"] = str(Path(__file__).parent.parent / cfg["output_dir"])
    prompts = load_config("config/prompts/multimodal_ocr.yaml")
    asyncio.run(run(cfg, prompts))
