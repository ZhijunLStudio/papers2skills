# papers2skills

Extract reusable, executable skills from academic papers using LLMs.

A 5-step pipeline that crawls arXiv, downloads PDFs, converts to markdown, summarizes with LLMs, and distills actionable skills in Claude Code SKILL.md format.

## Why This Architecture?

### Why convert PDF to text instead of feeding screenshots directly to a multimodal LLM?

1. **信息密度**: 一篇论文 10-30 页，如果截图丢给多模态模型，多篇论文的图片很容易让模型混淆、丢失细节。文本形式信息密度更高，模型更容易准确理解。
2. **调用成本**: 逐页截图喂给多模态模型，一篇论文就需要 10-30 次调用（或一次发大量图片），token 消耗巨大。转成文本后，一篇论文一个请求即可处理。
3. **可复用性**: 文本格式可以做截断、批处理、token 计数等精细控制，图片做不到。
4. **准确率**: 对于学术论文这种结构化文本，OCR 提取文字的准确率远高于多模态模型"看图说话"。

### Why OCR (PaddleOCR-VL)?

大多数 ArXiv PDF 有文字层，PyMuPDF 可以直接提取。但部分扫描版 PDF 没有文字层，此时需要 OCR 回退。PaddleOCR-VL 是专门针对文档理解的视觉语言模型，在中英文 OCR 场景下精度很高。

## Quick Start

```bash
git clone https://github.com/ZhijunLStudio/papers2skills.git
cd papers2skills

# 1. Configure environment
cp .env.example .env
# Edit .env: set LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, OUTPUT_DIR

# 2. Install core dependencies
pip install aiohttp aiofiles pyyaml tiktoken PyMuPDF

# 3. (Optional) Install PaddleOCR-VL for scanned PDF support
#    Only needed if you set use_ocr_fallback: true in pipeline.yaml
pip install paddlepaddle paddleformers Pillow

# 4. Run full pipeline
bash run.sh

# Or run with debug mode (10 papers only)
python run_pipeline.py --config examples/config_debug.yaml
```

## Configuration

### Environment Variables (`.env`)

Secrets and paths are configured via environment variables. Copy `.env.example` to `.env`:

```env
LLM_API_KEY=your-api-key-here
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o
OUTPUT_DIR=./output
```

Works with any OpenAI-compatible API: OpenAI, Anthropic (via proxy), local LLMs, Baidu ERNIE, etc.

### Pipeline Config (`config/pipeline.yaml`)

Controls pipeline behavior. Uses `${VAR}` placeholders that resolve from environment variables:

- `max_papers` — limit papers processed (0 = unlimited, set to 10 for debugging)
- `output_dir` — where pipeline outputs go
- `arxiv.keywords` — arXiv search queries
- `pdf` — download settings
- `pdf2md` — PDF-to-markdown conversion (PyMuPDF + optional PaddleOCR-VL)
- `llm` — LLM API settings

### Prompt Config (`config/prompts/general.yaml`)

Controls how LLMs extract summaries and skills. Customize for your research domain by copying and editing. See `examples/prompts/multimodal_ocr.yaml` for a domain-specific example.

## Pipeline Steps

| Step | Name | Description |
|------|------|-------------|
| 0 | Crawl | Search arXiv for papers matching keywords |
| 1 | Download | Download PDFs with retry and resume support |
| 2 | PDF2MD | Convert PDFs to markdown (PyMuPDF, optional PaddleOCR-VL fallback) |
| 3 | Summarize | Extract structured summaries via LLM |
| 4 | Extract Skills | Distill skills from summaries, output SKILL.md files |

```bash
# Run all steps
bash run.sh

# Run specific steps
python run_pipeline.py --step 0,1       # crawl and download only
python run_pipeline.py --step 2,3,4     # process existing PDFs
python run_pipeline.py --step 3         # re-summarize only
```

## Customization

### Domain-Specific Prompts

Create a custom prompt file based on `config/prompts/general.yaml`. Reference it:

```bash
python run_pipeline.py --prompt config/prompts/my_domain.yaml
```

See `examples/prompts/multimodal_ocr.yaml` for an OCR/multimodal-focused example.

### LLM Providers

The LLM client works with any OpenAI-compatible API. Just set the correct `LLM_BASE_URL` and `LLM_MODEL` in `.env`.

## License

MIT
