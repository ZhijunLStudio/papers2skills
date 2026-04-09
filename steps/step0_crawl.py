"""
Step 0: arxiv 论文爬取
从 pipeline.yaml 读取搜索关键词和时间范围，输出 papers.json
"""

import asyncio
import aiohttp
import xml.etree.ElementTree as ET
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

ATOM_NS = "{http://www.w3.org/2005/Atom}"
OPENSEARCH_NS = "{http://a9.com/-/spec/opensearch/1.1/}"

BATCH_SIZE = 100
MAX_RETRIES = 5
RETRY_DELAY = 15.0


def _parse_entry(entry_elem) -> Optional[dict]:
    id_text = entry_elem.findtext(f"{ATOM_NS}id", "")
    arxiv_id = id_text.split("/abs/")[-1] if "/abs/" in id_text else id_text

    title = entry_elem.findtext(f"{ATOM_NS}title", "").strip()
    title = " ".join(title.split())

    authors = []
    for a in entry_elem.findall(f"{ATOM_NS}author"):
        name = a.findtext(f"{ATOM_NS}name", "")
        if name:
            authors.append(name)

    published = entry_elem.findtext(f"{ATOM_NS}published", "")
    summary = entry_elem.findtext(f"{ATOM_NS}summary", "").strip()
    summary = " ".join(summary.split())

    categories = [c.get("term", "") for c in entry_elem.findall(f"{ATOM_NS}category") if c.get("term")]

    pdf_url = ""
    for link in entry_elem.findall(f"{ATOM_NS}link"):
        if link.get("title") == "pdf":
            pdf_url = link.get("href", "")
            break
    if not pdf_url:
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"

    return {
        "id": arxiv_id,
        "title": title,
        "authors": authors,
        "published": published,
        "summary": summary,
        "arxiv_url": f"https://arxiv.org/abs/{arxiv_id}",
        "pdf_url": pdf_url,
        "categories": categories,
    }


async def _fetch_page(session, query, start, request_delay):
    params = {
        "search_query": query,
        "start": start,
        "max_results": BATCH_SIZE,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    for attempt in range(MAX_RETRIES):
        await asyncio.sleep(request_delay)
        try:
            async with session.get(
                "http://export.arxiv.org/api/query",
                params=params,
                timeout=aiohttp.ClientTimeout(total=60),
            ) as resp:
                if resp.status == 200:
                    root = ET.fromstring(await resp.text())
                    total = int(root.findtext(f"{OPENSEARCH_NS}totalResults", "0"))
                    entries = [_parse_entry(e) for e in root.findall(f"{ATOM_NS}entry")]
                    return total, [e for e in entries if e]
                elif resp.status in (429, 503):
                    await asyncio.sleep(RETRY_DELAY * (attempt + 1))
                else:
                    await asyncio.sleep(RETRY_DELAY)
        except Exception:
            await asyncio.sleep(RETRY_DELAY)
    return 0, []


async def _search_keyword(session, kw_name, query, date_start, date_end, seen_ids, request_delay):
    print(f"\n[KEYWORD] {kw_name}")
    total, first = await _fetch_page(session, query, 0, request_delay)
    print(f"  Total results: {total}")
    if total == 0:
        return []

    all_entries = first[:]
    total_pages = (total + BATCH_SIZE - 1) // BATCH_SIZE
    for page_idx, start in enumerate(range(BATCH_SIZE, total, BATCH_SIZE), start=2):
        print(f"  Fetching page {page_idx}/{total_pages}...")
        _, entries = await _fetch_page(session, query, start, request_delay)
        all_entries.extend(entries)
        if not entries:
            break

    # 日期过滤
    filtered = []
    for p in all_entries:
        try:
            pub = datetime.fromisoformat(p["published"].replace("Z", "+00:00")).replace(tzinfo=None)
            if date_start <= pub < date_end:
                filtered.append(p)
        except (ValueError, TypeError):
            continue

    # 去重
    unique = []
    for p in filtered:
        if p["id"] not in seen_ids:
            seen_ids.add(p["id"])
            p["keyword_matched"] = kw_name
            unique.append(p)

    print(f"  After date filter: {len(filtered)}, unique new: {len(unique)}")
    return unique


async def run(config: dict):
    """入口函数，由 run_pipeline.py 调用"""
    arxiv_cfg = config["arxiv"]
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    papers_file = output_dir / "papers.json"

    date_start = datetime.fromisoformat(arxiv_cfg["date_start"])
    date_end = datetime.fromisoformat(arxiv_cfg["date_end"])
    request_delay = arxiv_cfg.get("request_delay", 5.0)
    keywords = arxiv_cfg["keywords"]

    print(f"=== Step 0: Arxiv Crawl ===")
    print(f"Date range: {date_start.date()} ~ {date_end.date()}")
    print(f"Keywords: {len(keywords)}")
    print(f"Output: {papers_file}")

    start_time = time.time()
    seen_ids = set()
    all_papers = []

    headers = {"User-Agent": "paper2skill/1.0 (research)"}
    async with aiohttp.ClientSession(headers=headers) as session:
        for kw_name, query in keywords.items():
            try:
                papers = await _search_keyword(session, kw_name, query, date_start, date_end, seen_ids, request_delay)
                all_papers.extend(papers)
            except Exception as e:
                print(f"\n[ERROR] Keyword '{kw_name}' failed: {e}")

    all_papers.sort(key=lambda x: x["published"], reverse=True)

    # Apply max_papers limit (0 = unlimited)
    max_papers = config.get("max_papers", 0)
    if max_papers > 0 and len(all_papers) > max_papers:
        all_papers = all_papers[:max_papers]
        print(f"Limited to {max_papers} papers (max_papers)")

    output = {
        "metadata": {
            "crawl_time": datetime.now().isoformat(),
            "date_range": f"{date_start.date()} ~ {date_end.date()}",
            "keywords": list(keywords.keys()),
            "total_papers": len(all_papers),
        },
        "papers": all_papers,
    }

    with open(papers_file, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    elapsed = time.time() - start_time
    print(f"\n=== Step 0 Done ===")
    print(f"Total papers: {len(all_papers)}, Time: {elapsed:.1f}s")
    return papers_file


if __name__ == "__main__":
    import yaml
    cfg = yaml.safe_load(open("config/pipeline.yaml", encoding="utf-8"))
    cfg["output_dir"] = str(Path(__file__).parent.parent / cfg["output_dir"])
    asyncio.run(run(cfg))
