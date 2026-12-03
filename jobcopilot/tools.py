import json
import re
from pathlib import Path

from llama_index.core.workflow import Context

OUT = Path("outputs")
SKILLS = [
    "python", "sql", "docker", "kubernetes", "aws", "fastapi", "flask", "django",
    "llamaindex", "langchain", "langgraph", "rag", "pytorch", "tensorflow",
    "opencv", "git", "linux", "postgresql", "react", "typescript", "ci/cd",
]


def _skills_in(text: str) -> set:
    low = text.lower()
    return {s for s in SKILLS if re.search(r"(?<![a-z])" + re.escape(s) + r"(?![a-z])", low)}


def analyze_fit(cv_path: str, job_path: str) -> str:
    """Compare a CV file with a job description file. Skills are matched by code."""
    try:
        cv, job = Path(cv_path).read_text(), Path(job_path).read_text()
    except FileNotFoundError as e:
        return f"File not found: {e.filename}"
    need, have = _skills_in(job), _skills_in(cv)
    hit, miss = sorted(need & have), sorted(need - have)
    score = round(100 * len(hit) / len(need)) if need else 0
    return json.dumps({"job": job.strip().splitlines()[0], "score": score, "matched": hit, "missing": miss})


def company_notes(company: str, path: str = "samples/companies.json") -> str:
    """Look up what is known about a company in the local notes file."""
    data = json.loads(Path(path).read_text())
    return json.dumps(data.get(company.lower().strip(), {"about": "No notes for this company."}))


async def save_report(ctx: Context, section: str, text: str) -> str:
    """Save one section of the shared report: fit, company or letter."""
    state = await ctx.store.get("state")
    state.setdefault("reports", {})[section] = text
    await ctx.store.set("state", state)
    return f"Saved {section}."


async def read_reports(ctx: Context) -> str:
    """Read every section saved so far."""
    state = await ctx.store.get("state")
    return json.dumps(state.get("reports", {}))


def write_letter(company: str, role: str, body: str) -> str:
    """Write the cover letter to outputs/cover_letter.md."""
    OUT.mkdir(exist_ok=True)
    (OUT / "cover_letter.md").write_text(f"# Cover letter: {role} at {company}\n\n{body}\n")
    return "Wrote outputs/cover_letter.md."
