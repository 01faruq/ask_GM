"""
app.py
Clean, modern SaaS Streamlit UI for ask_GM (Learn2Earn & Talent Nation AI Assistant).

All retrieval, RBAC enforcement, caching, agent looping, and post-generation
verification live strictly inside src/harness.py and its supporting src/ modules.
"""

import hmac
import html
import re
from typing import Literal

import streamlit as st

from src.cache import SAMPLE_QUESTIONS
from src.config import settings
from src.harness import LANGFUSE_ENABLED, AskGMHarness

_YT_CITATION_RE = re.compile(r"^(.*?)\s*\[(\d{2}:\d{2}:\d{2})\]\((https?://[^\)]+)\)$")
_PDF_CITATION_RE = re.compile(r"^(.*?)\s*\((p\.\s*\d+)\)$")

_CUSTOM_CSS = """
<style>
[data-testid="stMainBlockContainer"] {
    max-width: 840px;
    padding-top: 1.25rem;
}

/* Top workspace breadcrumb bar */
.topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-bottom: 0.9rem;
    margin-bottom: 1.25rem;
    border-bottom: 1px solid #F1F5F9;
    font-size: 0.9rem;
    color: #6B7280;
}
.topbar-crumbs {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    font-weight: 500;
}
.topbar-active {
    color: #111827;
    font-weight: 600;
}
.topbar-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.22rem 0.65rem;
    border-radius: 9999px;
    background: #F8FAFC;
    border: 1px solid #E5E7EB;
    color: #374151;
    font-size: 0.8rem;
    font-weight: 500;
}

/* Sidebar typography & cards */
.brand-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.65rem;
}
.brand-left {
    display: flex;
    align-items: center;
    gap: 0.55rem;
}
.brand-mark {
    width: 28px;
    height: 28px;
    border-radius: 8px;
    background: #111827;
    color: #FFFFFF;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 0.82rem;
    font-weight: 700;
    letter-spacing: -0.02em;
}
.brand-name {
    font-size: 1.2rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #111827;
}
.version-pill {
    padding: 0.16rem 0.55rem;
    border-radius: 9999px;
    background: #ECFDF5;
    border: 1px solid #A7F3D0;
    color: #065F46;
    font-size: 0.78rem;
    font-weight: 600;
}
.workspace-card {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 10px;
    padding: 0.6rem 0.8rem;
    margin-bottom: 1.15rem;
    box-shadow: 0 1px 2px rgba(16, 24, 40, 0.03);
}
.workspace-title {
    font-size: 0.9rem;
    font-weight: 600;
    color: #111827;
    margin: 0;
}
.workspace-sub {
    font-size: 0.8rem;
    color: #6B7280;
    margin: 0.1rem 0 0 0;
}
.sidebar-section {
    font-size: 0.74rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #6B7280;
    margin: 1.1rem 0 0.45rem 0;
}
.status-card {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 10px;
    padding: 0.7rem 0.85rem;
    display: flex;
    flex-direction: column;
    gap: 0.45rem;
    font-size: 0.86rem;
    color: #374151;
}
.status-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.status-left {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-weight: 500;
}
.status-val {
    font-size: 0.8rem;
    color: #6B7280;
}
.dot-green {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #10B981;
    display: inline-block;
}
.dot-muted {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #9CA3AF;
    display: inline-block;
}
.dot-red {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #EF4444;
    display: inline-block;
}

/* Empty-state Hero */
.hero-wrap {
    text-align: center;
    max-width: 640px;
    margin: 2.5rem auto 1.75rem auto;
}
.hero-kicker {
    display: inline-block;
    padding: 0.25rem 0.75rem;
    border-radius: 9999px;
    background: #F3F4F6;
    border: 1px solid #E5E7EB;
    color: #374151;
    font-size: 0.82rem;
    font-weight: 500;
    margin-bottom: 0.9rem;
}
.hero-title {
    font-size: 2.15rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    line-height: 1.2;
    color: #111827;
    margin: 0 0 0.65rem 0;
}
.hero-subtitle {
    font-size: 1.02rem;
    line-height: 1.6;
    color: #4B5563;
    margin: 0;
}

/* Starter suggestion cards targeted strictly via explicit widget keys */
[class*="st-key-starter_"] button {
    background-color: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 12px;
    padding: 0.85rem 1rem;
    min-height: 76px;
    justify-content: flex-start;
    text-align: left;
    font-size: 0.94rem;
    font-weight: 500;
    line-height: 1.45;
    color: #1F2937;
    box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
    transition: border-color 0.15s ease, box-shadow 0.15s ease, background-color 0.15s ease;
}
[class*="st-key-starter_"] button:hover {
    border-color: #111827;
    background-color: #F9FAFB;
    box-shadow: 0 3px 10px rgba(16, 24, 40, 0.06);
}
[class*="st-key-starter_"] button p {
    font-size: 0.94rem;
    line-height: 1.45;
    margin: 0;
}

/* Clean message cards */
[data-testid="stChatMessage"] {
    background-color: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 14px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.85rem;
    box-shadow: 0 1px 2px rgba(16, 24, 40, 0.03);
}
[data-testid="stChatMessageContent"] p,
[data-testid="stChatMessageContent"] li {
    font-size: 1rem;
    line-height: 1.68;
    color: #111827;
}

/* Source citation chips */
.source-chip-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin: 0.7rem 0 0.65rem 0;
}
a.source-chip,
span.source-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.32rem;
    padding: 0.3rem 0.72rem;
    border-radius: 9999px;
    background-color: #F8FAFC;
    border: 1px solid #E2E8F0;
    color: #334155;
    font-size: 0.83rem;
    font-weight: 500;
    text-decoration: none;
    transition: border-color 0.15s ease, color 0.15s ease, background-color 0.15s ease;
}
a.source-chip:hover {
    border-color: #059669;
    background-color: #ECFDF5;
    color: #065F46;
}

/* Elevated bottom chat input */
[data-testid="stChatInput"] > div {
    border-radius: 14px !important;
    border: 1px solid #D1D5DB !important;
    box-shadow: 0 4px 18px rgba(15, 23, 42, 0.06) !important;
}
</style>
"""


@st.cache_resource
def get_harness() -> AskGMHarness:
    """Initialize and cache the runtime agent harness across Streamlit reruns."""
    return AskGMHarness()


def _init_session_state() -> None:
    if "chat_histories" not in st.session_state:
        st.session_state.chat_histories = {"public": [], "fellow": []}
    if "messages" not in st.session_state:
        st.session_state.messages = st.session_state.chat_histories["public"]


def _compact_source_title(title: str) -> str:
    """Shortens long document/Town Hall titles into crisp source chip labels."""
    month_match = re.search(
        r"\(((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2}),\s*\d{4}\)",
        title,
    )
    if "Town Hall" in title and month_match:
        return f"{month_match.group(1)} Town Hall"
    if "Public Program Guide" in title:
        return "Public Program Guide"
    if "Enrollment Agreement" in title:
        return "Enrollment Agreement"
    if "Policy Changelog" in title:
        return "2026 Policy Changelog"
    return title[:40].rstrip() + ("..." if len(title) > 40 else "")


def _format_timestamp(ts_hms: str) -> str:
    hrs, mins, secs = ts_hms.split(":")
    if hrs == "00":
        return f"{mins}:{secs}"
    return f"{int(hrs)}:{mins}:{secs}"


def _dedup_source_chips(citations: list[str]) -> list[tuple[str, str | None]]:
    """Parses and deduplicates citations into clean (chip_label, optional_url) pairs."""
    chips: list[tuple[str, str | None]] = []
    seen: set[tuple[str, str | None]] = set()

    for raw in citations:
        text = raw.strip()
        if not text:
            continue

        yt_match = _YT_CITATION_RE.match(text)
        if yt_match:
            raw_title, ts_hms, url = yt_match.groups()
            label = f"📹 {_compact_source_title(raw_title)} · {_format_timestamp(ts_hms)}"
            item = (label, url)
        else:
            pdf_match = _PDF_CITATION_RE.match(text)
            if pdf_match:
                raw_title, page_ref = pdf_match.groups()
                label = f"📄 {_compact_source_title(raw_title)} · {page_ref}"
                item = (label, None)
            elif " — " in text:
                doc_part, sec_part = text.split(" — ", 1)
                short_sec = re.sub(r"^\d+\.\s*", "", sec_part).strip()
                if len(short_sec) > 28:
                    short_sec = short_sec[:27].rstrip() + "…"
                label = f"📘 {_compact_source_title(doc_part)} · {short_sec}"
                item = (label, None)
            else:
                short_label = text[:42].rstrip() + ("…" if len(text) > 42 else "")
                item = (f"📄 {short_label}", None)

        if item not in seen:
            seen.add(item)
            chips.append(item)

    return chips


def _render_source_chips(citations: list[str]) -> None:
    """Renders deduplicated clickable source chips below an assistant message."""
    chips = _dedup_source_chips(citations)
    if not chips:
        return

    chip_html_parts: list[str] = []
    for label, url in chips:
        escaped_label = html.escape(label)
        if url:
            escaped_url = html.escape(url, quote=True)
            chip_html_parts.append(
                f'<a class="source-chip" href="{escaped_url}" target="_blank" '
                f'rel="noopener noreferrer">{escaped_label}</a>'
            )
        else:
            chip_html_parts.append(f'<span class="source-chip">{escaped_label}</span>')

    st.html(f'<div class="source-chip-row">{"".join(chip_html_parts)}</div>')


def _render_trace_expander(trace: dict) -> None:
    """Renders a compact Harness Trace inspector under an assistant reply."""
    steps = trace.get("steps_used", 0)
    latency = trace.get("latency_ms", 0)
    mode_tag = "Cache Hit" if trace.get("cache_hit") else "Live"
    label = f"Harness Trace · {steps} step(s) · {latency}ms · {mode_tag}"

    with st.expander(label, icon=":material/terminal:", expanded=False):
        total_tokens = trace.get("prompt_tokens", 0) + trace.get("completion_tokens", 0)
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Role", str(trace.get("role", "public")).title())
        col2.metric("Steps", steps)
        col3.metric("Latency", f"{latency} ms")
        col4.metric("Tokens", total_tokens)

        st.markdown(
            f"- **Namespaces:** `{trace.get('namespaces_queried', [])}`\n"
            f"- **Verifier:** `{'pass' if trace.get('verifier_passed', True) else 'fail'}` · "
            f"**Flags:** `{trace.get('verifier_flags', [])}`\n"
            f"- **Doc IDs:** `{trace.get('retrieved_doc_ids', [])}`\n"
            f"- **Dates:** `{trace.get('retrieved_dates', [])}`"
        )
        tool_calls = trace.get("tool_calls", [])
        if tool_calls:
            st.json(tool_calls)


def _version_pill_label(kb_version: str) -> str:
    suffix = kb_version.split("-")[-1]
    return suffix if suffix.startswith("v") else kb_version


def main() -> None:
    st.set_page_config(
        page_title="ask_GM — Learn2Earn & Talent Nation AI Assistant",
        page_icon=":material/forum:",
        layout="centered",
    )
    st.html(_CUSTOM_CSS)
    _init_session_state()

    version_tag = _version_pill_label(settings.kb_version)

    # --- Sidebar ---
    with st.sidebar:
        st.html(
            '<div class="brand-row">'
            '<div class="brand-left">'
            '<span class="brand-mark">GM</span>'
            '<span class="brand-name">ask_GM</span>'
            "</div>"
            f'<span class="version-pill">{html.escape(version_tag)}</span>'
            "</div>"
            '<div class="workspace-card">'
            '<p class="workspace-title">Learn2Earn &amp; Talent Nation</p>'
            '<p class="workspace-sub">AI Policy &amp; Fellowship Assistant</p>'
            "</div>"
        )

        st.html('<div class="sidebar-section">Access Mode</div>')
        selected_mode = st.segmented_control(
            "Access mode",
            options=["Public", "Fellow"],
            default="Public",
            selection_mode="single",
            required=True,
            key="access_mode_control",
            label_visibility="collapsed",
            width="stretch",
        )

        fellow_unlocked = False
        if selected_mode == "Fellow":
            entered_code = st.text_input(
                "Fellow access code",
                type="password",
                key="fellow_access_code_input",
                placeholder="Enter Fellow access code",
                help="Authorized Enrolled Fellows only. Unlocks internal policy clauses.",
            )
            if entered_code:
                if settings.fellow_access_code and hmac.compare_digest(
                    entered_code.strip(), settings.fellow_access_code
                ):
                    fellow_unlocked = True
                    st.caption(":green[:material/lock_open:] Internal access unlocked")
                else:
                    st.caption(":red[:material/lock:] Invalid access code")
            else:
                st.caption(":gray[:material/lock:] Enter code to unlock Fellow scope")

        active_role: Literal["public", "fellow"] = (
            "fellow" if (selected_mode == "Fellow" and fellow_unlocked) else "public"
        )

        st.html('<div class="sidebar-section">Harness Controls</div>')
        use_cache = st.toggle("Response cache", value=True, key="toggle_response_cache")
        show_inspector = st.toggle("Harness inspector", value=True, key="toggle_harness_inspector")

        st.space("small")
        if st.button("New chat", icon=":material/edit_square:", width="stretch"):
            st.session_state.chat_histories[active_role] = []
            st.session_state.messages = st.session_state.chat_histories[active_role]
            st.rerun()

        harness: AskGMHarness | None = None
        harness_error: str | None = None
        try:
            harness = get_harness()
            pinecone_dot = "dot-green"
            pinecone_state = settings.pinecone_index_name
        except Exception as exc:
            harness_error = str(exc)
            pinecone_dot = "dot-red"
            pinecone_state = "Unavailable"

        langfuse_dot = "dot-green" if LANGFUSE_ENABLED else "dot-muted"
        langfuse_state = "Enabled" if LANGFUSE_ENABLED else "Disabled"

        st.html(
            '<div class="sidebar-section">System</div>'
            '<div class="status-card">'
            '<div class="status-item">'
            f'<span class="status-left"><span class="{pinecone_dot}"></span>Pinecone</span>'
            f'<span class="status-val">{html.escape(pinecone_state)}</span>'
            "</div>"
            '<div class="status-item">'
            f'<span class="status-left"><span class="{langfuse_dot}"></span>Langfuse</span>'
            f'<span class="status-val">{html.escape(langfuse_state)}</span>'
            "</div>"
            "</div>"
        )

    # Sync active role messages cleanly so RBAC contexts never cross-bleed
    messages: list[dict] = st.session_state.chat_histories[active_role]
    st.session_state.messages = messages

    scope_label = "Enrolled Fellow" if active_role == "fellow" else "Public Applicant"
    st.html(
        '<div class="topbar">'
        '<div class="topbar-crumbs">'
        "<span>Learn2Earn</span><span>&rsaquo;</span>"
        "<span>ask_GM</span><span>&rsaquo;</span>"
        f'<span class="topbar-active">{html.escape(scope_label)}</span>'
        "</div>"
        f'<span class="topbar-pill">KB {html.escape(version_tag)} · Verified Harness</span>'
        "</div>"
    )

    if selected_mode == "Fellow" and not fellow_unlocked:
        st.warning(
            "Fellow mode is locked until a valid access code is entered in the sidebar. "
            "Queries currently run under Public Applicant access.",
            icon=":material/lock:",
        )

    if harness_error:
        st.error(f"Could not initialize AskGMHarness: {harness_error}")
        return

    assert harness is not None

    # --- Empty-State Hero + 2x2 Starter Cards vs. Active Chat Canvas ---
    hero_slot = st.empty()
    selected_starter: str | None = None

    if not messages:
        with hero_slot.container():
            scope_desc = (
                "Searching both Public Town Halls and the internal Enrollment Agreement."
                if active_role == "fellow"
                else "Ask about sponsorships, 2027 internships, stipends, assessment fees, and timelines."
            )
            st.html(
                '<div class="hero-wrap">'
                '<span class="hero-kicker">Learn2Earn &amp; Talent Nation</span>'
                '<h1 class="hero-title">How can I help you today?</h1>'
                f'<p class="hero-subtitle">{html.escape(scope_desc)}</p>'
                "</div>"
            )
            cols = st.columns(2, gap="small")
            for idx, sample_q in enumerate(SAMPLE_QUESTIONS[active_role]):
                if cols[idx % 2].button(
                    sample_q,
                    key=f"starter_{active_role}_{idx}",
                    width="stretch",
                ):
                    selected_starter = sample_q

    for msg in messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_source_chips(msg.get("citations", []))
                if show_inspector and "trace" in msg:
                    _render_trace_expander(msg["trace"])

    typed_prompt = st.chat_input(
        "Send a message to ask_GM...",
        submit_mode="disable",
    )

    pending_prompt = typed_prompt or selected_starter
    from_starter = bool(selected_starter and not typed_prompt)

    if pending_prompt:
        hero_slot.empty()
        api_history = (
            None
            if from_starter
            else [{"role": m["role"], "content": m["content"]} for m in messages]
        )

        with st.chat_message("user"):
            st.markdown(pending_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching Learn2Earn knowledge base..."):
                result = harness.run(
                    query=pending_prompt,
                    role=active_role,
                    chat_history=api_history,
                    use_cache=use_cache,
                )
            st.markdown(result.answer)
            _render_source_chips(result.citations)
            if show_inspector:
                _render_trace_expander(result.trace.model_dump())

        messages.append({"role": "user", "content": pending_prompt})
        messages.append(
            {
                "role": "assistant",
                "content": result.answer,
                "citations": result.citations,
                "trace": result.trace.model_dump(),
            }
        )


if __name__ == "__main__":
    main()
