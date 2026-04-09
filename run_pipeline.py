#!/usr/bin/env python3
"""
papers2skills pipeline entry point
Supports running all steps or specific steps

Usage:
  python run_pipeline.py                    # run all steps (0,1,2,3,4)
  python run_pipeline.py --step 3           # only step 3
  python run_pipeline.py --step 3,4         # steps 3 and 4
  python run_pipeline.py --prompt config/prompts/my_domain.yaml  # custom prompts
"""

import argparse
import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from lib.utils import load_config_with_env


def parse_args():
    parser = argparse.ArgumentParser(description="papers2skills pipeline")
    parser.add_argument(
        "--step", type=str, default="all",
        help="Steps: 0=crawl, 1=download, 2=pdf2md, 3=summarize, 4=extract_skills, all=0,1,2,3,4"
    )
    parser.add_argument(
        "--config", type=str, default="config/pipeline.yaml",
        help="Pipeline config file path"
    )
    parser.add_argument(
        "--prompt", type=str, default="config/prompts/general.yaml",
        help="Prompt config file path (for steps 3, 4)"
    )
    return parser.parse_args()


# Load .env file if present
def _load_env():
    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        with open(env_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    key, _, value = line.partition("=")
                    key = key.strip()
                    value = value.strip().strip("'\"")
                    os.environ.setdefault(key, value)


async def main():
    _load_env()
    args = parse_args()
    base_dir = Path(__file__).parent

    # Load config with env var resolution
    config = load_config_with_env(str(base_dir / args.config))

    # Resolve output_dir (relative paths resolve against cwd, not project dir)
    output_dir_str = config.get("output_dir", ".")
    if not output_dir_str:
        output_dir_str = "."
    if not os.path.isabs(output_dir_str):
        output_dir_str = str(Path.cwd() / output_dir_str)
    config["output_dir"] = output_dir_str

    # Load prompts if available
    prompts = None
    prompt_path = base_dir / args.prompt
    if prompt_path.exists():
        prompts = load_config_with_env(str(prompt_path))
        print(f"Prompt config: {prompt_path}")

    # Parse steps
    if args.step == "all":
        steps = [0, 1, 2, 3, 4]
    else:
        steps = [int(s.strip()) for s in args.step.split(",")]

    print(f"Pipeline config: {args.config}")
    print(f"Output dir: {config['output_dir']}")
    print(f"Steps to run: {steps}")
    print()

    for step in steps:
        if step == 0:
            from steps.step0_crawl import run as crawl
            await crawl(config)
        elif step == 1:
            from steps.step1_download import run as download
            await download(config)
        elif step == 2:
            from steps.step2_pdf2md import run as pdf2md
            await pdf2md(config)
        elif step == 3:
            from steps.step3_summarize import run as summarize
            await summarize(config, prompts)
        elif step == 4:
            from steps.step4_extract_skills import run as extract
            await extract(config, prompts)
        else:
            print(f"Unknown step: {step}")
        print()

    print("=== Pipeline Complete ===")


if __name__ == "__main__":
    asyncio.run(main())
