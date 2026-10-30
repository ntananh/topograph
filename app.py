"""Gradio web UI for the topograph vault query system."""

from __future__ import annotations

import re
from collections.abc import Iterator

import gradio as gr
from sentence_transformers import CrossEncoder, SentenceTransformer

from query import (
    EMBED_MODEL,
    OLLAMA_MODEL,
    RELEVANCE_THRESHOLD,
    RERANK_MODEL,
    TOP_K_FINAL,
    CacheData,
    build_context,
    load_cache,
    query_advanced,
    query_classic,
)

print("Loading cache and models...")
_cache: CacheData = load_cache()
_embed_model: SentenceTransformer = SentenceTransformer(EMBED_MODEL)
_reranker: CrossEncoder = CrossEncoder(RERANK_MODEL)
print("Ready.")


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --bg:       #1c1c1e;
    --surface:  #2c2c2e;
    --surface2: #3a3a3c;
    --border:   rgba(255,255,255,0.07);
    --border2:  rgba(255,255,255,0.13);
    --text:     #f5f5f7;
    --muted:    #8e8e93;
    --blue:     #0a84ff;
    --blue-d:   #0060df;
    --green:    #30d158;
    --orange:   #ff9f0a;
    --red:      #ff453a;
    --font:     'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif;
    --mono:     ui-monospace, 'SF Mono', SFMono-Regular, Menlo, monospace;
}

.gradio-container, .gradio-container * {
    font-family: var(--font) !important;
    box-sizing: border-box;
}

.gradio-container {
    background: var(--bg) !important;
    color: var(--text) !important;
    max-width: 100% !important;
    padding: 0 !important;
    margin: 0 !important;
}

/* Strip all default block chrome */
.gradio-container .block,
.gradio-container .form,
.gradio-container .gap,
.gradio-container .panel {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}

/* ── Three-panel shell ───────────────────────────── */

#left-panel {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
    padding: 28px 20px 24px !important;
    min-height: 100vh !important;
    overflow-y: auto !important;
}

#center-panel {
    background: var(--bg) !important;
    padding: 24px 28px !important;
    display: flex !important;
    flex-direction: column !important;
}

#right-panel {
    background: var(--surface) !important;
    border-left: 1px solid var(--border) !important;
    padding: 28px 20px 24px !important;
    min-height: 100vh !important;
    overflow-y: auto !important;
}

/* ── Branding ───────────────────────────────────── */

#branding h2 {
    font-size: 20px !important;
    font-weight: 700 !important;
    color: var(--text) !important;
    margin: 0 0 4px !important;
    letter-spacing: -0.3px !important;
}

#branding p {
    font-size: 12px !important;
    color: var(--muted) !important;
    margin: 0 0 28px !important;
    line-height: 1.5 !important;
}

/* ── Section headings ───────────────────────────── */

.gradio-container h3 {
    font-size: 10px !important;
    font-weight: 600 !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    color: var(--muted) !important;
    margin: 0 0 10px !important;
}

/* ── Labels ─────────────────────────────────────── */

.gradio-container label span,
.gradio-container [class*="label"] span {
    color: var(--muted) !important;
    font-size: 11px !important;
    font-weight: 500 !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
}

/* ── Radio ──────────────────────────────────────── */

.gradio-container .radio-group,
.gradio-container [class*="radio"] {
    background: transparent !important;
}

.gradio-container input[type="radio"] {
    accent-color: var(--blue) !important;
}

.gradio-container input[type="radio"] + span,
.gradio-container .radio-group label span {
    color: var(--text) !important;
    font-size: 14px !important;
    font-weight: 500 !important;
    text-transform: none !important;
    letter-spacing: 0 !important;
}

/* ── Sliders ────────────────────────────────────── */

.gradio-container input[type="range"] {
    accent-color: var(--blue) !important;
}

.gradio-container input[type="number"] {
    background: var(--surface2) !important;
    color: var(--text) !important;
    border: 1px solid var(--border2) !important;
    border-radius: 6px !important;
    font-size: 12px !important;
    font-family: var(--mono) !important;
    box-shadow: none !important;
}

/* ── Chatbot ────────────────────────────────────── */

.gradio-container .chatbot,
.gradio-container [data-testid="chatbot"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

.gradio-container .message,
.gradio-container [class*="message-bubble"] {
    font-size: 15px !important;
    line-height: 1.7 !important;
    color: var(--text) !important;
}

.gradio-container .message.user,
.gradio-container [class*="user"][class*="bubble"] {
    background: var(--surface2) !important;
    border: 1px solid var(--border2) !important;
    border-radius: 14px !important;
}

.gradio-container .message.bot,
.gradio-container [class*="bot"][class*="bubble"] {
    background: transparent !important;
    border: none !important;
}

/* ── Question input ─────────────────────────────── */

#question-box textarea {
    background: var(--surface) !important;
    color: var(--text) !important;
    border: 1px solid var(--border2) !important;
    border-radius: 12px !important;
    padding: 14px 18px !important;
    font-size: 15px !important;
    line-height: 1.5 !important;
    resize: none !important;
    transition: border-color 150ms, box-shadow 150ms !important;
}

#question-box textarea:focus {
    border-color: var(--blue) !important;
    box-shadow: 0 0 0 3px rgba(10,132,255,0.18) !important;
    outline: none !important;
}

#question-box textarea::placeholder {
    color: var(--muted) !important;
}

/* ── Buttons ────────────────────────────────────── */

.gradio-container button {
    background: var(--surface2) !important;
    color: var(--text) !important;
    border: 1px solid var(--border2) !important;
    border-radius: 8px !important;
    font-size: 14px !important;
    font-weight: 500 !important;
    transition: background 150ms !important;
    cursor: pointer !important;
    box-shadow: none !important;
}

.gradio-container button:hover {
    background: rgba(255,255,255,0.1) !important;
}

.gradio-container button.primary,
.gradio-container button[class*="primary"],
.gradio-container .submit-button,
.gradio-container button[aria-label*="ubmit"] {
    background: var(--blue) !important;
    border-color: var(--blue) !important;
    color: #fff !important;
}

.gradio-container button.primary:hover {
    background: var(--blue-d) !important;
}

/* ── Input row alignment ────────────────────────── */

#input-row {
    align-items: center !important;
    gap: 8px !important;
}

#input-row > * {
    margin: 0 !important;
}

/* ── Status bar ─────────────────────────────────── */

#status-bar {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
    margin-top: 6px !important;
}

#status-bar input,
#status-bar textarea {
    background: transparent !important;
    color: var(--muted) !important;
    border: none !important;
    font-size: 12px !important;
    font-family: var(--mono) !important;
    padding: 4px 0 !important;
    box-shadow: none !important;
}

/* ── Sources list ───────────────────────────────── */

#sources-list {
    overflow-y: auto !important;
    max-height: calc(100vh - 100px) !important;
}

#sources-list p {
    color: var(--text) !important;
    font-size: 14px !important;
    line-height: 1.6 !important;
    margin: 4px 0 !important;
}

#sources-list strong {
    color: var(--text) !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    line-height: 1.4 !important;
}

#sources-list em {
    color: var(--muted) !important;
    font-style: normal !important;
    font-size: 11px !important;
    font-family: var(--mono) !important;
}

#sources-list code {
    font-family: var(--mono) !important;
    font-size: 11px !important;
    background: transparent !important;
    color: var(--green) !important;
    padding: 0 !important;
}

#sources-list blockquote {
    border-left: 2px solid var(--border2) !important;
    color: var(--muted) !important;
    margin: 6px 0 0 !important;
    padding: 0 0 0 10px !important;
    font-size: 13px !important;
    line-height: 1.55 !important;
}

#sources-list hr {
    border: none !important;
    border-top: 1px solid var(--border) !important;
    margin: 14px 0 !important;
}

/* ── Misc chrome ────────────────────────────────── */

footer, .footer-text, .show-api,
.gradio-container [class*="show-api"] { display: none !important; }

.gradio-container button[aria-label="Reset"] { display: none !important; }

::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--surface2); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--muted); }
"""


def _clean_snippet(raw: str, max_chars: int = 160) -> str:
    """Strip YAML frontmatter and markdown syntax, return plain-text preview."""
    s = raw.strip()
    if s.startswith("---"):
        m = re.search(r"\n---\s*\n", s[3:])
        if m:
            s = s[3 + m.end():].strip()
        else:
            s = ""
    s = re.sub(r"^#+\s+", "", s, flags=re.MULTILINE)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = re.sub(r"[*_`]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return "…"
    return (s[:max_chars] + "…") if len(s) > max_chars else s


def _get_clean_snippet(note_id: str, max_chars: int = 160) -> str:
    if note_id not in _cache.note_id_to_index:
        return "…"
    return _clean_snippet(_cache.note_texts[_cache.note_id_to_index[note_id]], max_chars)


def _score_badge(score: float) -> str:
    color = "#30d158" if score >= 0.7 else "#ff9f0a" if score >= 0.4 else "#ff453a"
    return (
        f'<span style="background:{color};color:#000;padding:2px 7px;'
        f'border-radius:4px;font-size:11px;font-weight:700;'
        f'font-family:ui-monospace,monospace">{score:.3f}</span>'
    )


def _format_sources(results, gap: bool = False) -> str:
    if not results:
        return "*No notes retrieved yet.*"
    lines: list[str] = []
    for i, r in enumerate(results, 1):
        badge = _score_badge(min(r.score, 1.0))
        parts = r.note_id.split("/")
        short_path = "/".join(parts[-2:]) if len(parts) >= 2 else r.note_id
        snippet = _get_clean_snippet(r.note_id)
        lines.append(f"**{i:02d} · {r.title}**")
        lines.append(f"{badge} *{short_path}*")
        lines.append(f"> {snippet}")
        if i < len(results):
            lines.append("\n---\n")
    if gap:
        lines.append("\n---\n")
        lines.append("**Knowledge gap detected**")
        lines.append("*No notes scored above the threshold.*")
    return "\n".join(lines)


def _stream_ollama(question: str, context: str) -> Iterator[str]:
    try:
        import ollama
        prompt = (
            "Answer using ONLY the context below. "
            "Cite sources as [note title] inline. "
            "If context is insufficient, say so.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
        )
        for chunk in ollama.generate(
            model=OLLAMA_MODEL,
            prompt=prompt,
            stream=True,
            options={"num_predict": 512},
        ):
            yield chunk["response"]
            if chunk.get("done"):
                break
    except Exception as e:
        yield f"\n\n`[ollama unavailable: {e}]`"


def respond(
    question: str,
    history: list[dict],
    pipeline: str,
    top_k: int,
    threshold: float,
):
    if not question.strip():
        yield history, "*Run a query to see sources.*", "● ready"
        return

    history = history + [{"role": "user", "content": question}]
    yield history, "*Encoding query…*", "▸ encoding"

    if pipeline == "Advanced RAG":
        yield history, "*Hybrid retrieval + reranking…*", "▸ retrieving"
        results, _, gap = query_advanced(
            question,
            top_k_final=top_k,
            threshold=threshold,
            cache=_cache,
            embed_model=_embed_model,
            reranker=_reranker,
        )
        sources_md = _format_sources(results, gap)
    else:
        yield history, "*Dense retrieval…*", "▸ retrieving"
        results, _ = query_classic(
            question,
            top_k=top_k,
            cache=_cache,
            embed_model=_embed_model,
        )
        sources_md = _format_sources(results)
        gap = False

    if gap:
        gap_message = (
            "**Knowledge gap detected.** No retrieved note scored above the relevance "
            "threshold, so synthesis was skipped to avoid hallucinating an answer "
            "from off-topic context. Try a different phrasing, or add notes on this "
            "topic to the vault and re-index."
        )
        history = history + [{"role": "assistant", "content": gap_message}]
        yield history, sources_md, "● done · gap detected"
        return

    yield history, sources_md, "▸ generating"

    context = build_context(
        [
            (r.note_id, _cache.note_texts[_cache.note_id_to_index[r.note_id]])
            for r in results
            if r.note_id in _cache.note_id_to_index
        ],
        _cache.meta,
    )

    history = history + [{"role": "assistant", "content": ""}]
    for token in _stream_ollama(question, context):
        history[-1]["content"] += token
        yield history, sources_md, "▸ generating"

    yield history, sources_md, "● done"


theme = gr.themes.Base(
    primary_hue="blue",
    neutral_hue="gray",
    font=[
        gr.themes.GoogleFont("Inter"),
        "-apple-system",
        "BlinkMacSystemFont",
        "system-ui",
        "sans-serif",
    ],
).set(
    body_background_fill="#1c1c1e",
    body_text_color="#f5f5f7",
    background_fill_primary="#1c1c1e",
    background_fill_secondary="#2c2c2e",
    border_color_primary="rgba(255,255,255,0.07)",
    block_background_fill="#1c1c1e",
    block_border_color="rgba(255,255,255,0.07)",
    block_border_width="0px",
    block_radius="0px",
    block_label_background_fill="transparent",
    block_label_text_color="#8e8e93",
    block_title_text_color="#f5f5f7",
    input_background_fill="#2c2c2e",
    input_border_color="rgba(255,255,255,0.13)",
    input_radius="10px",
    button_primary_background_fill="#0a84ff",
    button_primary_background_fill_hover="#0060df",
    button_primary_text_color="#ffffff",
    button_primary_border_color="#0a84ff",
    button_secondary_background_fill="#3a3a3c",
    button_secondary_background_fill_hover="rgba(255,255,255,0.1)",
    button_secondary_text_color="#f5f5f7",
    button_secondary_border_color="rgba(255,255,255,0.13)",
    slider_color="#0a84ff",
)


with gr.Blocks(title="topograph") as demo:
    with gr.Row(equal_height=True):

        # ── Left panel: settings ──────────────────────────────────
        with gr.Column(scale=1, min_width=220, elem_id="left-panel"):
            gr.Markdown(
                "## topograph\n\nLocal semantic search and Q&A over your Obsidian vault.",
                elem_id="branding",
            )

            gr.Markdown("### Pipeline")
            pipeline_select = gr.Radio(
                choices=["Advanced RAG", "Classic RAG"],
                value="Advanced RAG",
                label="",
                container=False,
            )

            gr.Markdown("### Results")
            top_k_slider = gr.Slider(
                minimum=1, maximum=10, value=TOP_K_FINAL, step=1,
                label="top-k",
            )

            gr.Markdown("### Gap Threshold")
            threshold_slider = gr.Slider(
                minimum=0.0, maximum=1.0, value=RELEVANCE_THRESHOLD, step=0.05,
                label="advanced rag only",
            )

        # ── Center panel: chat ────────────────────────────────────
        with gr.Column(scale=3, min_width=420, elem_id="center-panel"):
            chatbot = gr.Chatbot(
                label="",
                show_label=False,
                height=580,
                layout="bubble",
                elem_id="chat",
                avatar_images=None,
            )
            with gr.Row(elem_id="input-row"):
                question_box = gr.Textbox(
                    placeholder="Ask anything about your vault…",
                    show_label=False,
                    scale=5,
                    submit_btn=True,
                    container=False,
                    elem_id="question-box",
                    lines=1,
                    max_lines=4,
                )
                clear_btn = gr.Button("Clear", scale=1, variant="secondary")
            status_box = gr.Textbox(
                value="● ready",
                show_label=False,
                interactive=False,
                max_lines=1,
                container=False,
                elem_id="status-bar",
            )

        # ── Right panel: retrieved notes ──────────────────────────
        with gr.Column(scale=2, min_width=280, elem_id="right-panel"):
            gr.Markdown("### Retrieved Notes")
            sources_box = gr.Markdown(
                value="*Run a query to see sources.*",
                elem_id="sources-list",
            )

    inputs = [question_box, chatbot, pipeline_select, top_k_slider, threshold_slider]
    outputs = [chatbot, sources_box, status_box]

    question_box.submit(fn=respond, inputs=inputs, outputs=outputs).then(
        fn=lambda: "", outputs=question_box
    )
    clear_btn.click(
        fn=lambda: ([], "*Run a query to see sources.*", "● ready"),
        outputs=[chatbot, sources_box, status_box],
    )


if __name__ == "__main__":
    demo.launch(server_port=7860, share=False, theme=theme, css=CSS, show_error=True)
