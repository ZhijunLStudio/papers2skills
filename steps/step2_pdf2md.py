"""
Step 2: PDF → Markdown
优先使用 PyMuPDF 提取文本（ArXiv PDF 通常有文字层），
回退到 PaddleOCR-VL 仅对扫描件使用
"""

import asyncio
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from lib.utils import load_config


def _extract_text_pymupdf(pdf_path: Path, max_pages: int = 50) -> list:
    """用 PyMuPDF 提取每页文本"""
    import fitz
    doc = fitz.open(str(pdf_path))
    page_count = min(doc.page_count, max_pages)
    pages = []
    for i in range(page_count):
        text = doc[i].get_text()
        pages.append(text)
    doc.close()
    return pages


def _pdf_to_images(pdf_path: Path, max_pages: int = 50) -> list:
    """将 PDF 每页转为 PIL Image（OCR 回退用）"""
    import fitz
    from PIL import Image

    doc = fitz.open(str(pdf_path))
    page_count = min(doc.page_count, max_pages)
    images = []
    for i in range(page_count):
        page = doc[i]
        pix = page.get_pixmap(dpi=150)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        if max(pix.width, pix.height) > 2000:
            ratio = 2000 / max(pix.width, pix.height)
            img = img.resize((int(pix.width * ratio), int(pix.height * ratio)), Image.LANCZOS)
        images.append(img)
    doc.close()
    return images


def _ocr_page(model, processor, gen_config, image) -> str:
    """用 PaddleOCR-VL 识别单页图片"""
    import paddle
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "OCR this page. Output the text content in markdown format."},
        ],
    }]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pd",
    )
    with paddle.no_grad():
        outputs = model.generate(**inputs, generation_config=gen_config, max_new_tokens=2048)
        output_ids = outputs[0].tolist()[0]
        text = processor.decode(output_ids, skip_special_tokens=True)
    return text[0] if isinstance(text, list) and text else str(text)


async def run(config: dict):
    output_dir = Path(config["output_dir"])
    md_dir = output_dir / "mds"
    md_dir.mkdir(parents=True, exist_ok=True)

    pdf_input_dir = config.get("pdf_input_dir", "")
    if pdf_input_dir:
        pdf_dir = Path(pdf_input_dir)
    else:
        pdf_dir = output_dir / "pdfs"

    pdf2md_cfg = config.get("pdf2md", {})
    max_pages = pdf2md_cfg.get("paddleocr_vl", {}).get("max_pages", 50)
    use_ocr_fallback = pdf2md_cfg.get("use_ocr_fallback", False)

    pdf_files = sorted(pdf_dir.glob("*.pdf"))

    print("=== Step 2: PDF → Markdown ===")
    print(f"PDF source: {pdf_dir}")
    print(f"Total PDFs: {len(pdf_files)}")
    print(f"Output: {md_dir}/")
    print(f"OCR fallback: {use_ocr_fallback}")
    print()

    existing = sum(1 for f in pdf_files if (md_dir / f"{f.stem}.md").exists() and (md_dir / f"{f.stem}.md").stat().st_size > 10)
    print(f"Already converted: {existing}")

    ocr_model = None
    if use_ocr_fallback:
        # 延迟加载 OCR 模型
        loop = asyncio.get_event_loop()
        ocr_model = await loop.run_in_executor(None, _load_ocr_model, pdf2md_cfg)

    ok, skip, fail, ocr_count = 0, 0, 0, 0
    start_time = time.time()

    for i, pdf_path in enumerate(pdf_files, 1):
        md_name = pdf_path.stem + ".md"
        md_path = md_dir / md_name

        # 跳过已转换的
        if md_path.exists() and md_path.stat().st_size > 10:
            skip += 1
            continue

        stem = pdf_path.stem
        parts = stem.split("_", 2)
        arxiv_id = parts[0] if parts else stem
        title = parts[2] if len(parts) > 2 else stem.replace("_", " ")

        t0 = time.time()
        try:
            # 先尝试 PyMuPDF 文本提取
            pages = await asyncio.get_event_loop().run_in_executor(
                None, _extract_text_pymupdf, pdf_path, max_pages
            )

            # 检查是否有有意义的文本
            total_text = "".join(pages)
            has_text = len(total_text.strip()) > 200

            md_parts = [f"# {title}\n\n- **arxiv_id**: `{arxiv_id}`\n- **PDF**: `{pdf_path.name}`\n"]

            if has_text:
                # PyMuPDF 提取成功
                for page_idx, text in enumerate(pages, 1):
                    if text.strip():
                        md_parts.append(f"\n## Page {page_idx}\n\n{text}\n")
            elif use_ocr_fallback and ocr_model:
                # 回退到 OCR
                ocr_count += 1
                model, processor, gen_config = ocr_model
                images = await asyncio.get_event_loop().run_in_executor(
                    None, _pdf_to_images, pdf_path, max_pages
                )
                for page_idx, img in enumerate(images, 1):
                    try:
                        text = await asyncio.get_event_loop().run_in_executor(
                            None, _ocr_page, model, processor, gen_config, img
                        )
                        if text.strip():
                            md_parts.append(f"\n## Page {page_idx}\n\n{text}\n")
                    except Exception as e:
                        md_parts.append(f"\n## Page {page_idx}\n\n> OCR failed: {e}\n")
            else:
                # 无文本且不使用 OCR
                md_parts.append(f"\n> No text extracted. Pages: {len(pages)}\n")

            md_path.write_text("".join(md_parts), encoding="utf-8")
            ok += 1

            elapsed = time.time() - t0
            total_done = ok + skip + fail
            method = "OCR" if not has_text and use_ocr_fallback else "text"
            if i % 10 == 0 or elapsed > 5:
                print(f"  [{total_done}/{len(pdf_files)}] OK  {arxiv_id}  {method}  {elapsed:.1f}s")

        except Exception as e:
            fail += 1
            md_path.write_text(
                f"# {title}\n\n- **arxiv_id**: `{arxiv_id}`\n- **Status**: Error\n- **Error**: {e}\n",
                encoding="utf-8"
            )
            print(f"  [{ok+skip+fail}/{len(pdf_files)}] FAIL  {arxiv_id}: {str(e)[:80]}")

        # 每 50 篇打印进度
        if i % 50 == 0:
            elapsed_total = time.time() - start_time
            speed = ok / elapsed_total * 3600 if elapsed_total > 0 else 0
            print(f"  --- Progress: {ok} converted, {skip} skipped, {fail} failed, "
                  f"speed: {speed:.0f} papers/h ---")

    total_time = time.time() - start_time
    print(f"\n=== Step 2 Done ===")
    print(f"Converted: {ok}, Skipped: {skip}, Failed: {fail}, OCR fallback used: {ocr_count}")
    print(f"Total time: {total_time:.1f}s ({total_time/60:.1f}min)")
    return md_dir


def _load_ocr_model(pdf2md_cfg: dict):
    """加载 PaddleOCR-VL 模型"""
    import paddle
    from paddleformers.transformers import AutoModelForConditionalGeneration, AutoProcessor
    from paddleformers.generation import GenerationConfig

    paddle_cfg = pdf2md_cfg.get("paddleocr_vl", {})
    model_path = paddle_cfg.get("model_path", "PaddlePaddle/PaddleOCR-VL")
    device = paddle_cfg.get("device", "gpu")
    gpu_id = paddle_cfg.get("gpu_id", 0)

    cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    device_str = f"{device}:0" if cuda_vis else f"{device}:{gpu_id}"
    paddle.set_device(device_str)

    print(f"  Loading PaddleOCR-VL model on {device_str} ...")
    model = AutoModelForConditionalGeneration.from_pretrained(model_path, convert_from_hf=True).eval()
    model.config._attn_implementation = "flashmask"
    model.visual.config._attn_implementation = "flashmask"
    processor = AutoProcessor.from_pretrained(model_path)
    gen_config = GenerationConfig(
        do_sample=False, bos_token_id=1, eos_token_id=2, pad_token_id=0, use_cache=True
    )
    print(f"  Model loaded on {device_str}.")
    return model, processor, gen_config


if __name__ == "__main__":
    cfg = load_config("config/pipeline.yaml")
    asyncio.run(run(cfg))
