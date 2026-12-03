# Job Copilot swarm

A small team of LlamaIndex agents that prepare a job application: one compares your CV with the job, one looks up the company, one writes the cover letter. It runs in two ways, a swarm and a supervisor, so you can compare them on the same task.

Same use case in two more repos: [single agent](https://github.com/dark0danger/jobcopilotagent) and [research agent](https://github.com/dark0danger/jobcopilotresearch).

## The agents

| Agent | Does | Tools |
|---|---|---|
| cv_analyst | Compares the CV with the job, saves the fit | `analyze_fit`, `save_report` |
| company_researcher | Looks up the company, saves a note | `company_notes`, `save_report` |
| letter_writer | Reads the saved sections, writes the letter | `read_reports`, `write_letter` |
| supervisor (supervisor mode only) | Sends the work to each agent and writes the final summary | `read_reports` |

All of them are `FunctionAgent`s inside one `AgentWorkflow`. They share state through the workflow context, so a section saved by one agent can be read by the next.

## Swarm mode

No one is in charge. Each agent hands off to the next with the built in `handoff` tool.

```
cv_analyst -> company_researcher -> letter_writer
```

## Supervisor mode

Every agent can only hand back to the supervisor, and the supervisor decides who goes next.

```
supervisor -> cv_analyst -> supervisor -> company_researcher -> supervisor -> letter_writer -> supervisor
```

## Run it

Python 3.10 or newer.

```bash
git clone https://github.com/dark0danger/jobcopilotswarm.git
cd jobcopilotswarm
pip install -r requirements.txt
export GROQ_API_KEY=...        # free key from console.groq.com
python -m jobcopilot --mode swarm
python -m jobcopilot --mode supervisor
```

Use `--cv` and `--job` to point at your own files. The first line of the job file is `Title at Company`.

## Demo without a key

```bash
python -m jobcopilot --demo --mode swarm
python -m jobcopilot --demo --mode supervisor
```

The demo runs a fixed script through the same workflow, tools and handoffs, and prints each handoff. The cover letter lands in `outputs/cover_letter.md`.

## Tests

```bash
pytest -q
```

They check the tools, the handoff order in both modes, and that the letter is written.

## Layout

```
jobcopilot/agent.py     builds the team, both modes, demo script
jobcopilot/tools.py     the tools
jobcopilot/prompts.py   one prompt per agent
jobcopilot/llm.py       Groq setup and the scripted run
samples/                CV, job and company notes
tests/
```
