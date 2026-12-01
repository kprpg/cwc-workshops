"""Local SRE agent backend using the signed-in GitHub Copilot account."""
import asyncio
import json
import os
import sqlite3
from collections.abc import Callable, Generator
from contextlib import closing, contextmanager
from datetime import time
from typing import Annotated, TypedDict
from uuid import uuid4

from copilot import (
    CopilotClient, PermissionRequest, RuntimeConnection, SessionEventOptions, SessionPermissionOptions,
    SessionToolOptions, define_tool,
)
from copilot.rpc import PermissionDecisionUserNotAvailable
from copilot.session import CopilotSession, PermissionInvocation, SystemMessageConfig
from copilot.session_events import (
    AssistantMessageData, AssistantMessageDeltaData, SessionEvent, ToolExecutionStartData, UserMessageData,
)
from copilot.tools import Tool
from pydantic import BaseModel, Field

from copilot_report import Details, IncidentId, PAGES, Postmortem, render_postmortem
from provided import COMMANDER_SYSTEM, DATA, INVESTIGATOR_SYSTEM, MEMORY_SEED, SKILLS, deploys, diffs, incidents, metrics

DB_PATH = DATA.parent / ".sre-copilot" / "state.sqlite3"
DEFAULT_MODEL = "claude-sonnet-5.5"


@contextmanager
def _db() -> Generator[sqlite3.Connection, None, None]:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DB_PATH)) as db, db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                investigations TEXT NOT NULL DEFAULT '{}', pdf BLOB
            );
            CREATE TABLE IF NOT EXISTS notes (
                id INTEGER PRIMARY KEY, incident_id TEXT NOT NULL, session_id TEXT NOT NULL,
                summary TEXT NOT NULL, written_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
        """)
        yield db


def list_sessions() -> dict[str, str]:
    with _db() as db:
        return dict(db.execute("SELECT id, created_at FROM sessions ORDER BY created_at DESC, rowid DESC"))


def session_outputs(session_id: str) -> tuple[dict[str, str], bytes | None]:
    with _db() as db:
        row = db.execute("SELECT investigations, pdf FROM sessions WHERE id = ?", (session_id,)).fetchone()
    if row is None:
        raise ValueError(f"Unknown workshop session: {session_id}")
    return json.loads(row[0]), row[1]


def team_history() -> dict[str, str]:
    return {path.relative_to(MEMORY_SEED).as_posix(): path.read_text(encoding="utf-8")
            for path in sorted(MEMORY_SEED.rglob("*.md"))}


def notebook() -> list[tuple[str, str, str, str]]:
    with _db() as db:
        return db.execute("""
            SELECT incident_id, summary, written_at, session_id FROM notes ORDER BY id DESC LIMIT 30
        """).fetchall()


Clock = Annotated[str, Field(pattern=r"^(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d$")]


class LogQuery(BaseModel):
    service: Annotated[str, Field(description="Service name, or 'all'.")]
    start_utc: Clock
    end_utc: Clock
    contains: Annotated[str, Field(min_length=1, max_length=120, description="Literal text in a message or request ID.")]


class MetricQuery(BaseModel):
    service: str
    metric: str


class DiffQuery(BaseModel):
    commit: Annotated[str, Field(pattern=r"^[a-f0-9]{7,40}$")]


class IncidentNote(BaseModel):
    incident_id: IncidentId
    summary: Details


def search_logs(query: LogQuery) -> dict:
    if query.service != "all" and query.service not in metrics:
        raise ValueError(f"Unknown service {query.service!r}. Choose from {', '.join(metrics)} or 'all'.")
    if time.fromisoformat(query.end_utc) <= time.fromisoformat(query.start_utc):
        raise ValueError("End UTC must be after start UTC (HH:MM:SS).")
    matches, total = [], 0
    needle = query.contains.casefold()
    with (DATA / "app.log").open(encoding="utf-8") as log:
        for line in log:
            row = json.loads(line)
            if not query.start_utc <= row["ts"][11:19] <= query.end_utc:
                continue
            if query.service not in ("all", row["service"]):
                continue
            if needle not in row["msg"].casefold() and needle not in row.get("request_id", "").casefold():
                continue
            total += 1
            if len(matches) < 20:
                matches.append({key: row[key] for key in ("ts", "service", "level", "msg", "request_id") if key in row})
    return {"total": total, "matches": matches, "truncated": total > len(matches)}


@define_tool(description="List the open workshop pages, with service, signal and time.", skip_permission=True)
def list_incidents() -> str:
    return json.dumps(incidents)


@define_tool(description="Get per-minute metrics; an unknown metric returns the valid metric names.", skip_permission=True)
def get_metrics(query: MetricQuery) -> str:
    series = metrics.get(query.service, {})
    return json.dumps(series[query.metric] if query.metric in series else
                      {service: list(values) for service, values in metrics.items()})


@define_tool(description="Get the last six hours of deploys, with timestamps and commits.", skip_permission=True)
def get_recent_deploys() -> str:
    return deploys


@define_tool(description="Get the unified diff for a workshop deploy commit.", skip_permission=True)
def get_diff(query: DiffQuery) -> str:
    return diffs.get(query.commit[:7], f"No workshop diff on file for {query.commit}.")


@define_tool(description="Search the synthetic app log by service, UTC time range and literal text. "
                         "Returns up to 20 matching records and their total count.", skip_permission=True)
async def find_log_evidence(query: LogQuery) -> str:
    return json.dumps(await asyncio.to_thread(search_logs, query))


@define_tool(description="Read the team's history and the latest agent notebook note per incident.", skip_permission=True)
def read_memory() -> str:
    latest = {}
    for incident, summary, _, _ in notebook():
        latest.setdefault(incident, summary)
    return json.dumps({"team_history": team_history(), "notebook": latest})


EVIDENCE_TOOLS = [list_incidents, get_metrics, get_recent_deploys, get_diff, find_log_evidence, read_memory]


def commander_model() -> str:
    return os.environ.get("SRE_COPILOT_MODEL", DEFAULT_MODEL)


def _instructions(role: str) -> str:
    runbook = (SKILLS / "incident-triage-runbook" / "SKILL.md").read_text(encoding="utf-8")
    return f"""{role}

{runbook}

Copilot workshop overrides: all log queries must use find_log_evidence; there are no mounted paths,
shell commands, or file-writing tools. Return findings in the reply rather than writing JSON to disk.
Use read_memory for team conventions and prior incidents, but corroborate notes with current evidence.
"""


class SessionOptions(TypedDict):
    model: str
    tools: SessionToolOptions
    permissions: SessionPermissionOptions
    system_message: SystemMessageConfig
    events: SessionEventOptions
    enable_config_discovery: bool


def _tool_options(tools: list[Tool]) -> SessionToolOptions:
    return {"definitions": tools, "available_tools": [f"custom:{tool.name}" for tool in tools]}


def _deny_other_permissions(
    _request: PermissionRequest, _invocation: PermissionInvocation,
) -> PermissionDecisionUserNotAvailable:
    return PermissionDecisionUserNotAvailable()


def _client() -> CopilotClient:
    runtime = RuntimeConnection.for_default(base_directory=str(DB_PATH.parent / "runtime"))
    return CopilotClient(mode="empty", runtime=runtime)


async def _reply(session: CopilotSession, prompt: str, timeout: float) -> str:
    event = await session.send_and_wait(prompt, timeout=timeout)
    if event is None or not isinstance(event.data, AssistantMessageData) or not event.data.content.strip():
        raise RuntimeError("Copilot ended the turn without a reply.")
    return event.data.content


async def _investigate(client: CopilotClient, model: str, incident_id: str) -> str:
    page = PAGES[incident_id]
    session = await client.create_session(
        model=model,
        tools=_tool_options(EVIDENCE_TOOLS),
        permissions={"on_request": _deny_other_permissions},
        system_message={"mode": "replace", "content": _instructions(INVESTIGATOR_SYSTEM)},
        enable_config_discovery=False,
    )
    try:
        async with session:
            return await _reply(session, f"Investigate {incident_id}: {page['signal']}, fired at {page['fired_at']}.", 120)
    finally:
        await client.delete_session(session.session_id)


async def run_turn(
    session_id: str | None, prompt: str,
    on_text: Callable[[str], None] | None = None,
    on_activity: Callable[[str], None] | None = None,
) -> tuple[str, str]:
    if session_id is not None and session_id not in list_sessions():
        raise ValueError(f"Unknown workshop session: {session_id}")
    sid = session_id or f"sre-workshop-{uuid4()}"
    findings: dict[str, str] = {}
    notes: dict[str, str] = {}
    pdf: bytes | None = None
    commander = commander_model()

    async with _client() as client:
        @define_tool(description="Dispatch one independent investigator per open page in parallel. "
                                 "Use once when asked to triage all open pages.", skip_permission=True)
        async def investigate_open_pages() -> str:
            if findings:
                return json.dumps(findings)
            if on_activity:
                on_activity(f"Investigating {', '.join(PAGES)} in parallel")
            model = os.environ.get("SRE_COPILOT_INVESTIGATOR_MODEL", commander)
            results = await asyncio.gather(
                *(_investigate(client, model, key) for key in PAGES), return_exceptions=True,
            )
            complete = {}
            for key, result in zip(PAGES, results, strict=True):
                if isinstance(result, BaseException):
                    raise RuntimeError(f"Investigator for {key} failed: {result}") from result
                complete[key] = result
            findings.update(complete)
            return json.dumps(findings)

        @define_tool(description="Save a concise evidence-backed investigation summary to the cross-session notebook.",
                     skip_permission=True)
        def save_incident_note(note: IncidentNote) -> str:
            if note.incident_id not in PAGES:
                raise ValueError("Only open workshop incidents can be saved.")
            notes[note.incident_id] = note.summary
            return "Note queued for the end of this turn."

        @define_tool(description="Build a downloadable postmortem PDF from verified findings and action items. "
                                 "Supply plain text, not markup or code.", skip_permission=True)
        def create_postmortem_pdf(report: Postmortem) -> str:
            nonlocal pdf
            pdf = render_postmortem(report)
            return "postmortem.pdf created for the dashboard's download button."

        tools = [*EVIDENCE_TOOLS, investigate_open_pages, save_incident_note, create_postmortem_pdf]
        system = _instructions(COMMANDER_SYSTEM) + """
Use investigate_open_pages once for a multi-page incident, and use only its returned reports
when comparing the pages. If it fails, explain the failure rather than inventing findings.
Before giving a diagnosis with verified findings, call save_incident_note once per page,
unless the user asks not to save it.
When the user requests a postmortem, use create_postmortem_pdf with the verified findings.
Mark symptoms of shared causes, use UTC, and include owner team and priority for each action.
Do not name individuals in the report. Tell the user when the download is ready.
"""
        config: SessionOptions = {
            "model": commander,
            "tools": _tool_options(tools),
            "system_message": {"mode": "replace", "content": system},
            "permissions": {"on_request": _deny_other_permissions},
            "events": {"streaming": True},
            "enable_config_discovery": False,
        }
        session = (
            await client.resume_session(sid, continue_pending_work=False, **config) if session_id else
            await client.create_session(session_id=sid, **config)
        )
        async with session:
            buffered = ""

            def observe(event: SessionEvent) -> None:
                nonlocal buffered
                if event.agent_id:
                    return
                if isinstance(event.data, AssistantMessageDeltaData) and on_text:
                    buffered += event.data.delta_content
                    on_text(buffered)
                elif isinstance(event.data, AssistantMessageData):
                    buffered = ""
                elif isinstance(event.data, ToolExecutionStartData) and on_activity:
                    on_activity(event.data.tool_name)

            session.on(observe)
            answer = await _reply(session, prompt, 300)

    with _db() as db:
        db.execute("INSERT OR IGNORE INTO sessions (id) VALUES (?)", (sid,))
        if findings:
            db.execute("UPDATE sessions SET investigations = ? WHERE id = ?", (json.dumps(findings), sid))
        if pdf is not None:
            db.execute("UPDATE sessions SET pdf = ? WHERE id = ?", (pdf, sid))
        db.executemany("INSERT INTO notes (incident_id, session_id, summary) VALUES (?, ?, ?)",
                       ((key, sid, summary) for key, summary in notes.items()))
    return sid, answer


async def history(session_id: str) -> list[tuple[str, str]]:
    if session_id not in list_sessions():
        raise ValueError(f"Unknown workshop session: {session_id}")
    async with _client() as client:
        async with await client.resume_session(
            session_id,
            continue_pending_work=False,
            suppress_resume_event=True,
            tools=_tool_options([]),
            permissions={"on_request": _deny_other_permissions},
            enable_config_discovery=False,
        ) as session:
            messages = []
            for event in await session.get_events():
                if event.agent_id:
                    continue
                if isinstance(event.data, UserMessageData):
                    messages.append(("user", event.data.content))
                elif isinstance(event.data, AssistantMessageData) and event.data.content:
                    messages.append(("assistant", event.data.content))
            return messages


async def delete_session(session_id: str) -> None:
    if session_id not in list_sessions():
        raise ValueError(f"Unknown workshop session: {session_id}")
    async with _client() as client:
        await client.delete_session(session_id)
    with _db() as db:
        db.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
