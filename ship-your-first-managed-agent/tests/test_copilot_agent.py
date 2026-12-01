import asyncio
import inspect
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from copilot import CopilotClient, CopilotSession, ToolInvocation, ToolResult
from copilot.session_events import AssistantMessageData

import copilot_agent as agent
from copilot_report import Postmortem, render_postmortem

REPORT = {
    "headline": "Checkout latency",
    "summary": "Checkout latency increased following the deploy.",
    "findings": [{
        "incident_id": "INC-2277",
        "root_cause": "Commit a3f9c21 introduced an N+1 query.",
        "timeline_utc": "14:31:18 deploy; 14:36:07 page.",
        "evidence": "Repeated per-order queries after the deploy.",
        "ruled_out": "Earlier auth errors cleared.",
        "fix": "Restore batching.",
    }],
    "actions": [{"owner_team": "Checkout", "priority": "P0", "action": "Revert the deploy."}],
}


class FixtureTools(unittest.TestCase):
    def test_log_search_filters_literal_text_by_service_and_time_and_caps_results(self):
        matching = {"service": "checkout", "ts": "2026-04-22T14:32:02Z", "msg": "SQL WHERE id = ?"}
        rows = [dict(matching, service="cart"), dict(matching, ts="2026-04-22T14:31:50Z"),
                dict(matching, msg="SQL WHERE id = 1"), *[matching] * 25]
        with TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "app.log").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            with patch.object(agent, "DATA", path):
                result = agent.search_logs(agent.LogQuery(
                    service="checkout", start_utc="14:32:00", end_utc="14:33:00", contains="id = ?",
                ))
        self.assertEqual(result, {"total": 25, "matches": [matching] * 20, "truncated": True})

    def test_report_rejects_incidents_not_in_the_workshop(self):
        report = Postmortem.model_validate(REPORT)
        report.findings[0].incident_id = "INC-0000"
        with self.assertRaisesRegex(ValueError, "distinct workshop incident"):
            render_postmortem(report)


class WorkshopTurn(unittest.IsolatedAsyncioTestCase):
    async def test_parallel_findings_notebook_and_pdf_survive_the_turn(self):
        client = AsyncMock(spec=CopilotClient)
        client.__aenter__.return_value = client
        session = AsyncMock(spec=CopilotSession)
        client.create_session.return_value = session
        started = set()
        ready = asyncio.Event()

        async def investigate(_client, _model, incident):
            started.add(incident)
            if started == agent.PAGES.keys():
                ready.set()
            await asyncio.wait_for(ready.wait(), timeout=1)
            return f"Report for {incident}"

        async def invoke(name, arguments):
            options = client.create_session.call_args.kwargs["tools"]
            self.assertIn(f"custom:{name}", options["available_tools"])
            tool = next(tool for tool in options["definitions"] if tool.name == name)
            assert tool.handler is not None
            result = tool.handler(ToolInvocation(tool_name=name, arguments=arguments))
            result = await result if inspect.isawaitable(result) else result
            assert isinstance(result, ToolResult)
            self.assertEqual(result.result_type, "success", result.error)
            return result.text_result_for_llm

        async def reply(_prompt, *, timeout):
            reports = json.loads(await invoke("investigate_open_pages", {}))
            self.assertEqual(reports.keys(), agent.PAGES.keys())
            await invoke("save_incident_note", {"incident_id": "INC-2277", "summary": "Batching regressed."})
            await invoke("create_postmortem_pdf", REPORT)
            return SimpleNamespace(data=AssistantMessageData(content="Postmortem ready.", message_id="reply"))

        session.send_and_wait.side_effect = reply
        with (
            TemporaryDirectory() as directory,
            patch.object(agent, "DB_PATH", Path(directory) / "state.sqlite3"),
            patch.object(agent, "_client", return_value=client),
            patch.object(agent, "_investigate", side_effect=investigate),
        ):
            sid, answer = await agent.run_turn(None, "Investigate the incidents and write a PDF.")
            self.assertEqual(answer, "Postmortem ready.")
            self.assertIn(sid, agent.list_sessions())
            reports, pdf = agent.session_outputs(sid)
            self.assertEqual(reports, {incident: f"Report for {incident}" for incident in agent.PAGES})
            assert pdf is not None
            self.assertTrue(pdf.startswith(b"%PDF-"))
            self.assertTrue(pdf.rstrip().endswith(b"%%EOF"))
            notes, = agent.notebook()
            self.assertEqual((notes[0], notes[1], notes[3]), ("INC-2277", "Batching regressed.", sid))


if __name__ == "__main__":
    unittest.main()
