# papers2skills

Extract reusable, executable skills from academic papers using LLMs.

A 5-step pipeline that crawls arXiv, downloads PDFs, converts to markdown, summarizes with LLMs, and distills actionable skills in Claude Code SKILL.md format.

## Quick Start

```bash
git clone https://github.com/ZhijunLStudio/papers2skills.git
cd papers2skills

# Configure
cp .env.example .env
# Edit .env with your LLM API key and output directory

# Install dependencies
pip install aiohttp aiofiles pyyaml tiktoken PyMuPDF

# Run full pipeline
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
| 2 | PDF2MD | Convert PDFs to markdown (PyMuPDF, optional PaddleOCR-VL) |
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

## PaddleOCR-VL Support

For scanned PDFs without text layers, install the OCR optional dependency:

```bash
pip install paddlepaddle paddleformers Pillow
```

Then set `use_ocr_fallback: true` in `config/pipeline.yaml` and configure `PADDLEOCR_VL_MODEL_PATH` in `.env`.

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
