"""Streamlit views for the opt-in Copilot backend."""
import asyncio
import sqlite3

import streamlit as st
from copilot import JsonRpcError

import copilot_agent as agent

_ERRORS = (JsonRpcError, OSError, RuntimeError, ValueError, sqlite3.Error)
_PICKER = "copilot_session_picker"
_HISTORY = "copilot_session_history"
_NEXT = "copilot_next_session"


def chat_panel(wide: bool = False) -> None:
    st.markdown("#### SRE AGENT · COPILOT")
    st.caption(f"Commander: `{agent.commander_model()}` · Uses your GitHub Copilot account")
    try:
        sessions = agent.list_sessions()
    except (OSError, sqlite3.Error) as exc:
        st.error(f"Could not open the local workshop state: {exc}")
        return

    if _NEXT in st.session_state:
        st.session_state[_PICKER] = st.session_state.pop(_NEXT)
    if _PICKER not in st.session_state or st.session_state[_PICKER] not in (None, *sessions):
        st.session_state[_PICKER] = next(iter(sessions), None)

    picker, delete = st.columns([8, 1])
    sid = picker.selectbox(
        "Workshop session", [None, *sessions], key=_PICKER,
        format_func=lambda value: f"{sessions[value]} UTC · {value[-6:]}" if value else "New session",
        label_visibility="collapsed",
    )
    if delete.button("", icon=":material/delete:", help="Delete session", disabled=sid is None) and sid is not None:
        try:
            asyncio.run(agent.delete_session(sid))
        except _ERRORS as exc:
            st.error(f"Could not delete the workshop session: {exc}")
        else:
            st.session_state[_NEXT] = None
            st.session_state.pop(_HISTORY, None)
            st.rerun()

    cached_sid, messages = st.session_state.get(_HISTORY, (None, []))
    if sid != cached_sid:
        try:
            messages = asyncio.run(agent.history(sid)) if sid else []
        except _ERRORS as exc:
            st.error(f"Could not reopen the workshop session: {exc}")
            return
        st.session_state[_HISTORY] = (sid, messages)

    with st.container(height=330 if wide else 400, border=False):
        for role, message in messages:
            st.chat_message(role).markdown(message)
        if not messages:
            st.caption("Try: *What caused the checkout latency spike?* or *Three pages are open. Run the incident.*")
        if question := st.chat_input("Ask the SRE agent", key="copilot_question"):
            st.chat_message("user").markdown(question)
            with st.chat_message("assistant"):
                with st.status("Working with Copilot...") as status:
                    activity = st.empty()
                    output = st.empty()
                    calls = []

                    def show_activity(text: str) -> None:
                        calls.append(text)
                        activity.caption(" · ".join(calls[-5:]))

                    def show_text(text: str) -> None:
                        output.markdown(text)

                    try:
                        new_sid, answer = asyncio.run(agent.run_turn(sid, question, show_text, show_activity))
                    except _ERRORS as exc:
                        status.update(label="Copilot turn failed", state="error")
                        st.error(str(exc))
                        st.caption("Check `copilot login` and that the configured Claude model is enabled for your account.")
                        return
            st.session_state[_HISTORY] = (new_sid, [*messages, ("user", question), ("assistant", answer)])
            st.session_state[_NEXT] = new_sid
            st.rerun()

    if sid:
        try:
            investigations, pdf = agent.session_outputs(sid)
        except _ERRORS as exc:
            st.error(f"Could not read the workshop session outputs: {exc}")
            return
        if investigations:
            with st.expander("Investigator reports · ran in parallel"):
                for incident, report in investigations.items():
                    st.markdown(f"**{incident}**\n\n{report}")
        if pdf is not None:
            st.download_button("Download postmortem PDF", pdf, "postmortem.pdf", mime="application/pdf")


def show_memory() -> None:
    st.markdown("##### TEAM HISTORY")
    st.caption("Read-only workshop notes from `memory-seed/`.")
    try:
        for path, content in agent.team_history().items():
            with st.expander(path):
                st.markdown(content)
        notes = agent.notebook()
    except (OSError, sqlite3.Error) as exc:
        st.error(f"Could not read the local workshop memory: {exc}")
        return
    st.markdown("##### AGENT NOTEBOOK")
    st.caption("Local investigation notes, newest first. Available to new Copilot sessions.")
    if not notes:
        st.caption("No investigation notes yet.")
    for incident, summary, written_at, session_id in notes:
        with st.expander(f"{incident} · {written_at} UTC · session {session_id[-6:]}"):
            st.markdown(summary)
