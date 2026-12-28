from __future__ import annotations

import os
import uuid

import streamlit as st
from openai import OpenAIError

import wk06_helpers as h
from wk06_day1_naive_rag_build import (
    ChunkingMode,
    RagSettings,
    ask_rag,
    build_index,
    chunk_documents,
    index_signature,
    load_cached_index,
    save_cached_index,
)

st.set_page_config(page_title="Week 6 RAG settings lab", page_icon=":material/search:")
st.title("Week 6 RAG settings lab")
st.caption(
    "Tune the Day 1 retrieval pipeline, inspect the retrieved context, and prompt the policy corpus."
)
st.session_state.setdefault("messages", [])
st.session_state.setdefault("rag_index", None)
st.session_state.setdefault("rag_index_signature", None)

with st.sidebar:
    st.header("RAG settings")
    chunking_labels: dict[str, ChunkingMode] = {
        "Character windows": "character",
        "Sentence boundaries": "sentence",
        "Policy sections": "section",
    }
    chunking_label = st.selectbox(
        "Chunking method",
        options=list(chunking_labels),
        key="chunking_method",
    )
    chunking = chunking_labels[chunking_label]
    if chunking == "character":
        chunk_size = st.number_input(
            "Chunk size (characters)",
            min_value=100,
            max_value=2000,
            value=500,
            step=50,
            key="chunk_size",
        )
        overlap = st.number_input(
            "Chunk overlap (characters)",
            min_value=0,
            max_value=int(chunk_size) - 1,
            value=min(50, int(chunk_size) - 1),
            step=10,
            key="chunk_overlap",
        )
    else:
        chunk_size = 500
        overlap = 50

    embed_models = list(dict.fromkeys([h.EMBED_MODEL, "text-embedding-3-small", "text-embedding-3-large"]))
    embed_model = st.selectbox(
        "Embedding model",
        options=embed_models,
        key="embedding_model",
    )
    chat_models = list(dict.fromkeys([h.CHAT_MODEL, "gpt-4o-mini", "gpt-4o"]))
    chat_model = st.selectbox("Chat model", options=chat_models, key="chat_model")
    top_k = st.slider("Retrieved chunks (Top-K)", min_value=1, max_value=10, value=3)
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.1,
        format="%.1f",
    )
    system_prompt = st.text_area(
        "System prompt",
        value=h.SYSTEM_PROMPT,
        height=180,
        key="system_prompt",
    )

    settings = RagSettings(
        chunking=chunking,
        chunk_size=int(chunk_size),
        overlap=int(overlap),
        embed_model=embed_model,
        chat_model=chat_model,
        top_k=top_k,
        temperature=temperature,
        system_prompt=system_prompt,
    )
    signature = index_signature(settings)
    preview_chunks = chunk_documents(h.POLICIES, settings)
    cached_index = load_cached_index(settings)
    has_api_key = bool(os.environ.get("OPENAI_API_KEY"))
    if has_api_key:
        st.success("OPENAI_API_KEY is available.")
    else:
        st.warning("Set OPENAI_API_KEY to build an index or submit prompts.")
    st.caption(
        f"{len(h.POLICIES)} policy documents · {len(preview_chunks)} chunks for these settings"
    )
    st.info(
        "Building an uncached index sends policy chunks to the embedding API and may incur charges. "
        "Submitting a prompt also calls the embedding and chat APIs."
    )
    if st.button(
        "Build index",
        icon=":material/database:",
        type="primary",
        disabled=not has_api_key and cached_index is None,
        width="stretch",
    ):
        try:
            if cached_index is None:
                cached_index = build_index(settings)
                save_cached_index(settings, cached_index)
                st.success("Built and cached the index for these settings.")
            else:
                st.success("Loaded the existing index for these settings.")
            st.session_state.rag_index = cached_index
            st.session_state.rag_index_signature = signature
        except (OpenAIError, RuntimeError, ValueError) as exc:
            st.error(f"Could not build the index: {exc}")

    if st.button(
        "Clear conversation",
        icon=":material/delete_sweep:",
        key="clear_conversation",
        width="stretch",
    ):
        st.session_state.messages = []
        st.rerun()

index: list[dict] | None = None
if st.session_state.rag_index_signature == signature:
    stored_index = st.session_state.rag_index
    if isinstance(stored_index, list):
        index = stored_index
if index is None:
    index = cached_index
    if index is not None:
        st.session_state.rag_index = index
        st.session_state.rag_index_signature = signature

index_ready = index is not None
st.caption(
    f"Index: {'ready' if index_ready else 'needs building'} · "
    f"chunking: {chunking_label} · embedding: {embed_model} · "
    f"Top-K: {top_k} · chat: {chat_model} · temperature: {temperature:.1f}"
)
if not index_ready:
    st.warning("Build an index for the selected chunking and embedding settings to start prompting.")
if not has_api_key:
    st.info("The existing embedding cache can be inspected without a key, but live prompting needs OPENAI_API_KEY.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message.get("error"):
            st.error(message["content"])
        else:
            st.markdown(message["content"])
        if details := message.get("details"):
            metrics = st.columns(4)
            metrics[0].metric("Retrieved chunks", len(details["hits"]))
            metrics[1].metric("Embedding tokens", f"{details['embed_tokens']:,}")
            metrics[2].metric(
                "Chat tokens",
                f"{details['tokens_in']:,} in / {details['tokens_out']:,} out",
            )
            metrics[3].metric("Latency", f"{details['latency_s']:.2f} s")
            st.caption(
                f"Approx. API cost using wk06_helpers.py rates: "
                f"${details['cost_usd']:.6f} · "
                f"retrieval {details['retrieval_s']:.2f}s · "
                f"generation {details['generation_s']:.2f}s"
            )
            checks = details["checks"]
            citation_status = (
                "no citations" if not checks["cited"] else f"{len(checks['cited'])} citation(s)"
            )
            if checks["invalid_cites"]:
                citation_status += f"; invalid: {', '.join(checks['invalid_cites'])}"
            if checks["uncited"]:
                citation_status += "; answer is uncited"
            st.caption(
                f"Answer checks: {'refused' if checks['refused'] else citation_status}."
            )
            with st.expander("Retrieved chunks and cosine scores"):
                for hit in details["hits"]:
                    st.markdown(f"**{hit['chunk_id']}** · similarity {hit['score']:.3f}")
                    st.code(hit["text"], language="markdown")
            with st.expander("Prompt sent to the model"):
                st.code(
                    f"SYSTEM:\n{details['system_prompt']}\n\nUSER:\n{details['prompt']}",
                    language="text",
                )
            st.caption(
                f"Settings for this answer: {details['chunking']} chunking · "
                f"K={details['top_k']} · {details['embed_model']} · "
                f"{details['chat_model']} · temperature={details['temperature']:.1f}"
            )

question = st.chat_input(
    "Ask a question about the Acme policies",
    disabled=not index_ready or not has_api_key,
)
if question and index is not None:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    try:
        with st.chat_message("assistant"):
            with st.status("Retrieving context and generating an answer", type="compact"):
                result = ask_rag(question, index, settings)
            st.markdown(result["answer"])
            details = {
                **result,
                "chunking": chunking_label,
                "top_k": top_k,
                "embed_model": embed_model,
                "chat_model": chat_model,
                "temperature": temperature,
            }
            metrics = st.columns(4)
            metrics[0].metric("Retrieved chunks", len(result["hits"]))
            metrics[1].metric("Embedding tokens", f"{result['embed_tokens']:,}")
            metrics[2].metric(
                "Chat tokens",
                f"{result['tokens_in']:,} in / {result['tokens_out']:,} out",
            )
            metrics[3].metric("Latency", f"{result['latency_s']:.2f} s")
            st.caption(
                f"Approx. API cost using wk06_helpers.py rates: "
                f"${result['cost_usd']:.6f} · "
                f"retrieval {result['retrieval_s']:.2f}s · "
                f"generation {result['generation_s']:.2f}s"
            )
            checks = result["checks"]
            citation_status = (
                "no citations" if not checks["cited"] else f"{len(checks['cited'])} citation(s)"
            )
            if checks["invalid_cites"]:
                citation_status += f"; invalid: {', '.join(checks['invalid_cites'])}"
            if checks["uncited"]:
                citation_status += "; answer is uncited"
            st.caption(
                f"Answer checks: {'refused' if checks['refused'] else citation_status}."
            )
            with st.expander("Retrieved chunks and cosine scores"):
                for hit in result["hits"]:
                    st.markdown(f"**{hit['chunk_id']}** · similarity {hit['score']:.3f}")
                    st.code(hit["text"], language="markdown")
            with st.expander("Prompt sent to the model"):
                st.code(
                    f"SYSTEM:\n{result['system_prompt']}\n\nUSER:\n{result['prompt']}",
                    language="text",
                )
            st.caption(
                f"Settings for this answer: {chunking_label} chunking · "
                f"K={top_k} · {embed_model} · {chat_model} · temperature={temperature:.1f}"
            )
        st.session_state.messages.append(
            {
                "id": uuid.uuid4().hex,
                "role": "assistant",
                "content": result["answer"],
                "details": details,
            }
        )
    except (OpenAIError, RuntimeError, ValueError) as exc:
        error_message = f"Could not answer this prompt: {exc}"
        with st.chat_message("assistant"):
            st.error(error_message)
        st.session_state.messages.append(
            {"id": uuid.uuid4().hex, "role": "assistant", "content": error_message, "error": True}
        )
