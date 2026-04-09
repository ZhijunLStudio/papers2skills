"""
Step 4: Batch-Based Skill Distillation
Reads all step3 summaries, batches them by token limit (64K),
extracts skills per batch, then merges all batch results into 2-5 final skills.
"""

import asyncio
import json
import sys
from pathlib import Path

import tiktoken

sys.path.insert(0, str(Path(__file__).parent.parent))
from lib.llm_client import LLMClient
from lib.utils import load_config, ensure_dir, load_summaries, sanitize_filename

MAX_TOKENS_PER_BATCH = 60000  # Leave room for prompt overhead
MAX_SKILLS = 5  # Maximum final skills to output
ENCODING_NAME = "cl100k_base"  # Default tokenizer for token counting


def _count_tokens(text: str, enc) -> int:
    """Count tokens in text (allow all special tokens)"""
    return len(enc.encode(text, disallowed_special=()))


def _batch_summaries_by_tokens(summaries: list[dict], max_tokens: int, enc) -> list[list[dict]]:
    """Split summaries into batches that fit within token limit"""
    batches = []
    current_batch = []
    current_tokens = 0

    for summary in summaries:
        summary_text = json.dumps(summary, ensure_ascii=False)
        summary_tokens = _count_tokens(summary_text, enc)

        # If single summary exceeds limit, truncate it
        if summary_tokens > max_tokens:
            truncated = summary_text[:max_tokens * 3]  # rough char estimate
            summary = json.loads(truncated + "}")
            summary_tokens = _count_tokens(json.dumps(summary, ensure_ascii=False), enc)

        if current_tokens + summary_tokens > max_tokens and current_batch:
            batches.append(current_batch)
            current_batch = []
            current_tokens = 0

        current_batch.append(summary)
        current_tokens += summary_tokens

    if current_batch:
        batches.append(current_batch)

    return batches


def _render_skill_md(skill: dict) -> str:
    """Render skill dict to Claude Code SKILL.md format"""
    name = skill.get("name", "unnamed")
    description = skill.get("description", "")
    when_to_use = skill.get("when_to_use", f"Use when the user needs {name.replace('_', ' ')}.")
    allowed_tools = skill.get("allowed_tools", ["Read", "Write", "Bash"])
    arguments = skill.get("arguments", [])
    argument_hint = skill.get("argument_hint", "")
    title = skill.get("title", name.replace("_", " ").title())
    goal = skill.get("goal", description)
    inputs = skill.get("inputs", [])
    steps = skill.get("steps", [])
    rules = skill.get("rules", [])
    source_papers = skill.get("source_papers", [])

    # Build frontmatter
    tools_yaml = "\n".join(f"  - {t}" for t in allowed_tools) if allowed_tools else "  - Read\n  - Write"
    args_yaml = ""
    if arguments:
        args_yaml = "arguments:\n" + "\n".join(f"  - {a}" for a in arguments) + "\n"
    hint_yaml = f'argument-hint: "{argument_hint}"\n' if argument_hint else ""

    # Build body sections
    inputs_section = ""
    if inputs:
        inputs_lines = []
        for inp in inputs:
            inp_name = inp.get("name", "input")
            inp_desc = inp.get("description", "")
            inputs_lines.append(f"- `${inp_name}`: {inp_desc}")
        inputs_section = "## Inputs\n" + "\n".join(inputs_lines) + "\n"

    steps_lines = []
    for step in steps:
        num = step.get("number", steps.index(step) + 1)
        step_name = step.get("name", f"Step {num}")
        desc = step.get("description", "")
        criteria = step.get("success_criteria", "")
        execution = step.get("execution", "Direct")

        steps_lines.append(f"### {num}. {step_name}\n")
        steps_lines.append(f"{desc}\n")
        if criteria:
            steps_lines.append(f"**Success criteria**: {criteria}\n")
        if execution and execution != "Direct":
            steps_lines.append(f"**Execution**: {execution}\n")
        steps_lines.append("")

    rules_section = ""
    if rules:
        rules_lines = [f"- {r}" for r in rules]
        rules_section = "## Rules\n" + "\n".join(rules_lines) + "\n"

    sources_section = ""
    if source_papers:
        sources_lines = [f"- `{pid}`" for pid in source_papers]
        sources_section = "## Source Papers\n" + "\n".join(sources_lines) + "\n"

    return f"""---
name: {name}
description: {description}
allowed-tools:
{tools_yaml}
when_to_use: {when_to_use}
{hint_yaml}{args_yaml}---
# {title}

{description}

## Goal

{goal}

{inputs_section}
## Steps

{"".join(steps_lines)}
{rules_section}
{sources_section}"""


def _parse_json_array(text: str) -> list:
    """Parse JSON array from LLM response"""
    text = text.strip()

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

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    start_idx = text.find("[")
    end_idx = text.rfind("]")
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        return json.loads(text[start_idx:end_idx + 1])

    raise ValueError(f"Could not parse JSON array: {text[:200]}")


async def _extract_batch_skills(
    llm: LLMClient,
    batch: list[dict],
    batch_idx: int,
    total_batches: int,
    prompt_cfg: dict,
    semaphore: asyncio.Semaphore,
) -> list:
    """Extract skills from one batch of summaries"""
    summaries_text = json.dumps(batch, ensure_ascii=False, indent=2)
    batch_papers = [s.get("paper_id", "?") for s in batch]

    system_prompt = prompt_cfg["system"]
    user_prompt = prompt_cfg["user"].replace("{summaries_batch}", summaries_text)

    async with semaphore:
        try:
            raw = await llm.chat(system_prompt, user_prompt)
            skills = _parse_json_array(raw)
            n_skills = len(skills) if isinstance(skills, list) else 0
            print(f"  Batch [{batch_idx+1}/{total_batches}]: {len(batch)} papers -> {n_skills} skills")
            return skills if isinstance(skills, list) else []
        except Exception as e:
            print(f"  Batch [{batch_idx+1}/{total_batches}]: ERROR - {str(e)[:200]}")
            return []


async def _merge_batch_skills(
    llm: LLMClient,
    all_batch_skills: list[list[dict]],
    merge_prompt_cfg: dict,
    semaphore: asyncio.Semaphore,
) -> list:
    """Merge skills from multiple batches into 2-5 final skills"""
    batch_text = ""
    for i, skills in enumerate(all_batch_skills):
        batch_text += f"\n--- Batch {i+1} ({len(skills)} skills) ---\n"
        batch_text += json.dumps(skills, ensure_ascii=False, indent=2)
        batch_text += "\n"

    system_prompt = merge_prompt_cfg["system"]
    user_prompt = merge_prompt_cfg["user"].replace("{batch_skills}", batch_text)

    async with semaphore:
        try:
            raw = await llm.chat(system_prompt, user_prompt)
            final_skills = _parse_json_array(raw)
            print(f"  Merge: {sum(len(s) for s in all_batch_skills)} skills -> {len(final_skills)} final skills")
            return final_skills if isinstance(final_skills, list) else []
        except Exception as e:
            print(f"  Merge ERROR: {str(e)[:200]}")
            # Fallback: return the largest batch's skills
            if all_batch_skills:
                return max(all_batch_skills, key=len)
            return []


async def run(config: dict, prompts: dict = None):
    output_dir = Path(config["output_dir"])
    summaries_dir = output_dir / "summaries"
    skills_dir = output_dir / "skills"
    ensure_dir(skills_dir)

    llm_cfg = config.get("llm", {})
    if not llm_cfg.get("base_url") or not llm_cfg.get("model"):
        print("ERROR: LLM config not set")
        return skills_dir

    llm = LLMClient(
        base_url=llm_cfg["base_url"],
        api_key=llm_cfg.get("api_key", ""),
        model=llm_cfg["model"],
        temperature=llm_cfg.get("temperature", 0.3),
        max_tokens=llm_cfg.get("max_tokens", 65536),
        extra_body=llm_cfg.get("extra_body"),
    )

    summaries = load_summaries(str(summaries_dir))
    if not summaries:
        print("ERROR: No summaries found. Run step 3 first.")
        return skills_dir

    prompts_cfg = prompts if prompts else {}
    extract_prompt_cfg = prompts_cfg.get("step4_extract_skills") or _default_extract_prompt()
    merge_prompt_cfg = prompts_cfg.get("step4_merge_skills") or _default_merge_prompt()

    max_concurrent = llm_cfg.get("max_concurrent", 3)
    semaphore = asyncio.Semaphore(max_concurrent)

    # Initialize tokenizer
    enc = tiktoken.get_encoding(ENCODING_NAME)

    print(f"=== Step 4: Batch Skill Distillation ===")
    print(f"Summaries: {len(summaries)}")
    print(f"Max tokens per batch: {MAX_TOKENS_PER_BATCH}")
    print(f"Concurrency: {max_concurrent}")
    print(f"Output: {skills_dir}/")
    print()

    # Batch summaries by token limit
    batches = _batch_summaries_by_tokens(summaries, MAX_TOKENS_PER_BATCH, enc)
    print(f"Split into {len(batches)} batches:")
    for i, batch in enumerate(batches):
        batch_text = json.dumps(batch, ensure_ascii=False)
        tokens = _count_tokens(batch_text, enc)
        paper_ids = [s.get("paper_id", "?") for s in batch]
        print(f"  Batch {i+1}: {len(batch)} papers, ~{tokens} tokens")

    print()

    # Phase 1: Extract skills from each batch concurrently
    print("--- Phase 1: Batch extraction ---")
    batch_tasks = [
        _extract_batch_skills(llm, batch, i, len(batches), extract_prompt_cfg, semaphore)
        for i, batch in enumerate(batches)
    ]
    all_batch_skills = await asyncio.gather(*batch_tasks, return_exceptions=True)

    # Filter out exceptions
    valid_batch_skills = []
    for result in all_batch_skills:
        if isinstance(result, list) and result:
            valid_batch_skills.append(result)

    if not valid_batch_skills:
        print("ERROR: No skills extracted from any batch")
        await llm.close()
        return skills_dir

    print(f"\nExtracted skills from {len(valid_batch_skills)} batches")
    total_intermediate = sum(len(s) for s in valid_batch_skills)
    print(f"Total intermediate skills: {total_intermediate}")
    print()

    # Phase 2: If multiple batches, merge them; otherwise use directly (cap at 5)
    if len(valid_batch_skills) == 1:
        final_skills = valid_batch_skills[0][:MAX_SKILLS]
        print("Single batch - using extracted skills directly (capped at 5)")
    else:
        print("--- Phase 2: Merge batch results ---")
        final_skills = await _merge_batch_skills(llm, valid_batch_skills, merge_prompt_cfg, semaphore)

    await llm.close()

    # Hard cap at MAX_SKILLS
    final_skills = final_skills[:MAX_SKILLS]

    # Save final skills as Claude Code directory format: skill-name/SKILL.md
    print(f"\n--- Saving {len(final_skills)} final skills ---")
    for skill in final_skills:
        dir_name = sanitize_filename(skill.get("name", "unnamed"), 40)
        skill_dir = skills_dir / dir_name
        skill_dir.mkdir(parents=True, exist_ok=True)
        md_path = skill_dir / "SKILL.md"
        md_path.write_text(_render_skill_md(skill), encoding="utf-8")
        n_steps = len(skill.get("steps", []))
        print(f"  Saved: {dir_name}/SKILL.md ({n_steps} steps)")

    print(f"\n=== Step 4 Done ===")
    print(f"Final skills: {len(final_skills)}")
    print(f"Output: {skills_dir}/")

    return skills_dir


def _default_extract_prompt():
    return {
        "system": "Extract 2-5 reusable skills from paper summaries. Output JSON array only.",
        "user": "Summaries:\n{summaries_batch}",
    }


def _default_merge_prompt():
    return {
        "system": "Merge batch skill lists into 2-5 final skills. Output JSON array only.",
        "user": "Batch skills:\n{batch_skills}",
    }


if __name__ == "__main__":
    cfg = load_config("config/pipeline.yaml")
    cfg["output_dir"] = str(Path(__file__).parent.parent / cfg["output_dir"])
    prompts = load_config("config/prompts/multimodal_ocr.yaml")
    asyncio.run(run(cfg, prompts))
