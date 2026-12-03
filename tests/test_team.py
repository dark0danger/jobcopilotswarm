import asyncio
import json

import pytest

from jobcopilot import agent, tools


@pytest.fixture(autouse=True)
def tmp_out(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "OUT", tmp_path)


def test_fit_numbers():
    r = json.loads(tools.analyze_fit("samples/cv.txt", "samples/job.txt"))
    assert r["score"] == 70 and "docker" in r["missing"]


def test_company_lookup():
    assert "search" in tools.company_notes("Northwind Labs")
    assert "No notes" in tools.company_notes("Nobody Inc")


@pytest.mark.parametrize("mode", ["swarm", "supervisor"])
def test_team_runs(mode, tmp_path, capsys):
    out = asyncio.run(agent.run(mode, "go", agent.demo_llms(mode), trace=True))
    assert "70 percent" in out
    assert (tmp_path / "cover_letter.md").exists()
    trace = capsys.readouterr().out
    if mode == "swarm":
        assert "handoff -> company_researcher" in trace and "handoff -> letter_writer" in trace
        assert "supervisor" not in trace
    else:
        assert trace.count("handoff -> supervisor") == 3
