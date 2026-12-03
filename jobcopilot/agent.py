import argparse
import asyncio

from llama_index.core.agent.workflow import AgentWorkflow, FunctionAgent, ToolCall

from . import prompts, tools
from .llm import ScriptedLLM, get_llm

NAMES = ["cv_analyst", "company_researcher", "letter_writer"]


def build_team(mode: str, llms: dict) -> AgentWorkflow:
    """swarm: each agent hands off to the next one. supervisor: all work goes through one lead."""
    if mode == "swarm":
        nxt = {"cv_analyst": ["company_researcher"], "company_researcher": ["letter_writer"], "letter_writer": []}
    else:
        nxt = {n: ["supervisor"] for n in NAMES}
    analyst = FunctionAgent(
        name="cv_analyst", description="Compares the CV with the job.",
        system_prompt=prompts.ANALYST, tools=[tools.analyze_fit, tools.save_report],
        llm=llms["cv_analyst"], can_handoff_to=nxt["cv_analyst"],
    )
    researcher = FunctionAgent(
        name="company_researcher", description="Looks up the company.",
        system_prompt=prompts.RESEARCHER, tools=[tools.company_notes, tools.save_report],
        llm=llms["company_researcher"], can_handoff_to=nxt["company_researcher"],
    )
    writer = FunctionAgent(
        name="letter_writer", description="Writes the cover letter.",
        system_prompt=prompts.WRITER, tools=[tools.read_reports, tools.write_letter],
        llm=llms["letter_writer"], can_handoff_to=nxt["letter_writer"],
    )
    agents = [analyst, researcher, writer]
    root = "cv_analyst"
    if mode == "supervisor":
        sup = FunctionAgent(
            name="supervisor", description="Routes the work and gives the final summary.",
            system_prompt=prompts.SUPERVISOR, tools=[tools.read_reports],
            llm=llms["supervisor"], can_handoff_to=NAMES,
        )
        agents.insert(0, sup)
        root = "supervisor"
    return AgentWorkflow(agents=agents, root_agent=root, initial_state={"reports": {}})


def _h(to, why):
    return {"call": "handoff", "args": {"to_agent": to, "reason": why}}


FIT = {"call": "analyze_fit", "args": {"cv_path": "samples/cv.txt", "job_path": "samples/job.txt"}}
SAVE_FIT = {"call": "save_report", "args": {"section": "fit", "text": "70 percent match. Missing: docker, kubernetes, sql."}}
CO = {"call": "company_notes", "args": {"company": "Northwind Labs"}}
SAVE_CO = {"call": "save_report", "args": {"section": "company", "text": "Ships vision and search models. Stack: Python, PyTorch, FastAPI."}}
READ = {"call": "read_reports", "args": {}}
LETTER = {"call": "write_letter", "args": {"company": "Northwind Labs", "role": "ML Engineer", "body":
    "I have four years of machine learning work in Python, PyTorch and FastAPI, and I built a RAG search service. "
    "I have not worked with Docker or Kubernetes in production yet and I am learning both."}}
SUMMARY = "Fit is 70 percent, missing docker, kubernetes and sql. Northwind ships vision and search models. Letter saved to outputs/cover_letter.md."


def demo_llms(mode: str) -> dict:
    if mode == "swarm":
        s = {
            "cv_analyst": [FIT, SAVE_FIT, _h("company_researcher", "fit is done")],
            "company_researcher": [CO, SAVE_CO, _h("letter_writer", "company notes are saved")],
            "letter_writer": [READ, LETTER, {"say": SUMMARY}],
        }
    else:
        s = {
            "supervisor": [
                _h("cv_analyst", "start with the fit"),
                _h("company_researcher", "fit is saved"),
                _h("letter_writer", "company is saved"),
                {"say": SUMMARY},
            ],
            "cv_analyst": [FIT, SAVE_FIT, _h("supervisor", "fit is saved")],
            "company_researcher": [CO, SAVE_CO, _h("supervisor", "company is saved")],
            "letter_writer": [READ, LETTER, _h("supervisor", "letter is written")],
        }
    return {k: ScriptedLLM(steps=v) for k, v in s.items()}


async def run(mode: str, request: str, llms: dict, trace: bool = False) -> str:
    team = build_team(mode, llms)
    handler = team.run(user_msg=request)
    async for ev in handler.stream_events():
        if trace and isinstance(ev, ToolCall):
            if ev.tool_name == "handoff":
                print(f"  handoff -> {ev.tool_kwargs.get('to_agent')}")
            else:
                print(f"  tool: {ev.tool_name}")
    return str(await handler)


def main() -> None:
    ap = argparse.ArgumentParser(prog="jobcopilot")
    ap.add_argument("--mode", choices=["swarm", "supervisor"], default="swarm")
    ap.add_argument("--demo", action="store_true", help="replay a fixed run, no key needed")
    ap.add_argument("--cv", default="samples/cv.txt")
    ap.add_argument("--job", default="samples/job.txt")
    ap.add_argument("--trace", action="store_true")
    a = ap.parse_args()
    if a.demo:
        print(f"demo: scripted run in {a.mode} mode\n")
        llms = demo_llms(a.mode)
        a.trace = True
        req = "Prepare my application to Northwind Labs."
    else:
        llm = get_llm()
        llms = {n: llm for n in NAMES + ["supervisor"]}
        req = f"Prepare my application. CV file: {a.cv}. Job file: {a.job}."
    print(asyncio.run(run(a.mode, req, llms, a.trace)))


if __name__ == "__main__":
    main()
