"""
Step 1: PDF 批量下载
读取 papers.json，并发下载 PDF，支持断点续传
"""

import asyncio
import aiohttp
import aiofiles
import json
import re
import time
from pathlib import Path

RETRY_TIMES = 3
RETRY_DELAY = 10.0


def _sanitize_filename(title: str, arxiv_id: str) -> str:
    clean_id = arxiv_id.replace("/", "_").replace("v", "_v")
    short = re.sub(r'[\\/:*?"<>|]', "_", title[:60]).strip(". ")
    return f"{clean_id}_{short}.pdf"


async def _download_one(session, paper, pdf_dir, semaphore, stats, cfg):
    arxiv_id = paper["id"]
    filename = _sanitize_filename(paper["title"], arxiv_id)
    filepath = pdf_dir / filename

    if filepath.exists() and filepath.stat().st_size > 10 * 1024:
        stats["skipped"] += 1
        return "skip"

    pdf_url = (paper.get("pdf_url") or f"https://arxiv.org/pdf/{arxiv_id}").replace("http://", "https://")
    timeout = cfg.get("timeout", 300)
    delay = cfg.get("request_delay", 1.5)

    async with semaphore:
        await asyncio.sleep(delay)
        for attempt in range(RETRY_TIMES):
            try:
                async with session.get(
                    pdf_url,
                    timeout=aiohttp.ClientTimeout(total=timeout, sock_read=timeout),
                    allow_redirects=True,
                ) as resp:
                    if resp.status == 200:
                        ct = resp.headers.get("Content-Type", "")
                        if "pdf" not in ct and "octet" not in ct:
                            stats["failed"] += 1
                            stats["failed_ids"].append(arxiv_id)
                            return "fail"
                        async with aiofiles.open(filepath, "wb") as f:
                            async for chunk in resp.content.iter_chunked(1024 * 64):
                                await f.write(chunk)
                        stats["downloaded"] += 1
                        done = stats["downloaded"] + stats["skipped"] + stats["failed"]
                        print(f"  [{done}/{stats['total']}] OK  {arxiv_id}")
                        return "ok"
                    elif resp.status == 404:
                        m = re.search(r"v(\d+)$", arxiv_id)
                        if m and int(m.group(1)) > 1:
                            fallback_id = re.sub(r"v\d+$", f"v{int(m.group(1)) - 1}", arxiv_id)
                            pdf_url = f"https://arxiv.org/pdf/{fallback_id}"
                            print(f"  [FALLBACK] {arxiv_id} → {fallback_id}")
                            await asyncio.sleep(1)
                            continue
                        break
                    elif resp.status in (429, 503):
                        await asyncio.sleep(RETRY_DELAY * (attempt + 1))
                    else:
                        await asyncio.sleep(RETRY_DELAY)
            except (asyncio.TimeoutError, Exception) as e:
                if filepath.exists() and filepath.stat().st_size > 50 * 1024:
                    stats["downloaded"] += 1
                    done = stats["downloaded"] + stats["skipped"] + stats["failed"]
                    print(f"  [{done}/{stats['total']}] OK(eof)  {arxiv_id}")
                    return "ok"
                print(f"  [{'TIMEOUT' if isinstance(e, asyncio.TimeoutError) else 'ERROR'} {attempt+1}] {arxiv_id}")
                await asyncio.sleep(RETRY_DELAY)

    stats["failed"] += 1
    stats["failed_ids"].append(arxiv_id)
    return "fail"


async def run(config: dict):
    output_dir = Path(config["output_dir"])
    papers_file = output_dir / "papers.json"
    pdf_dir = output_dir / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)

    pdf_cfg = config.get("pdf", {})
    max_concurrent = pdf_cfg.get("max_concurrent", 5)

    with open(papers_file, encoding="utf-8") as f:
        papers = json.load(f)["papers"]

    # Apply max_papers limit (0 = unlimited)
    max_papers = config.get("max_papers", 0)
    if max_papers > 0 and len(papers) > max_papers:
        papers = papers[:max_papers]
        print(f"Limited to {max_papers} papers (max_papers)")

    print(f"=== Step 1: Download PDFs ===")
    print(f"Papers: {len(papers)}, Concurrency: {max_concurrent}")
    print(f"Output: {pdf_dir}/")

    stats = {"total": len(papers), "downloaded": 0, "skipped": 0, "failed": 0, "failed_ids": []}
    semaphore = asyncio.Semaphore(max_concurrent)
    headers = {"User-Agent": "paper2skill/1.0 (research)"}
    start_time = time.time()

    async with aiohttp.ClientSession(headers=headers) as session:
        tasks = [_download_one(session, p, pdf_dir, semaphore, stats, pdf_cfg) for p in papers]
        await asyncio.gather(*tasks, return_exceptions=True)

    elapsed = time.time() - start_time
    print(f"\n=== Step 1 Done ===")
    print(f"Downloaded: {stats['downloaded']}, Skipped: {stats['skipped']}, Failed: {stats['failed']}")
    print(f"Time: {elapsed:.1f}s")

    if stats["failed_ids"]:
        fail_path = output_dir / "download_failed.txt"
        fail_path.write_text("\n".join(stats["failed_ids"]))
        print(f"Failed IDs: {fail_path}")

    return pdf_dir


if __name__ == "__main__":
    import yaml
    cfg = yaml.safe_load(open("config/pipeline.yaml", encoding="utf-8"))
    cfg["output_dir"] = str(Path(__file__).parent.parent / cfg["output_dir"])
    asyncio.run(run(cfg))
