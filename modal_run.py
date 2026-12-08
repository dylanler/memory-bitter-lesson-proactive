"""Ephemeral Modal GPU runner for Bitter Lesson vs. Oscillating Memory benchmark.

Runs all 4 Qwen2.5 model scales (0.5B, 1.5B, 3B, 7B-Instruct) across all 4
memory architectures:
  (A) sql_fts5           - Raw SQL + FTS5 event-log querying (Bitter Lesson)
  (B) dreaming           - Periodic LLM summary compression across sessions
  (C) dense_rag          - Dense vector RAG retrieval (BAAI/bge-small-en-v1.5)
  (D) hybrid_oscillating - Hybrid SQL + Oscillating Value Revival with hysteresis

Usage (ephemeral, auto-scales to zero when done):
    modal run modal_run.py
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import modal

APP_NAME = "memory-bitter-lesson-proactive-exp"
app = modal.App(APP_NAME)

gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "vllm==0.6.6.post1",
        "sentence-transformers==3.3.1",
        "transformers>=4.46.0",
        "numpy>=1.26.0",
        "scipy>=1.11.0",
    )
    .add_local_python_source("src")
)

MODELS = [
    ("qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B-Instruct", 0.5),
    ("qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", 1.5),
    ("qwen2.5-3b", "Qwen/Qwen2.5-3B-Instruct", 3.0),
    ("qwen2.5-7b", "Qwen/Qwen2.5-7B-Instruct", 7.0),
]


def _format_chat(tokenizer: Any, user_prompt: str) -> str:
    msgs = [
        {"role": "system", "content": "You are a precise, concise AI agent. Follow formatting instructions strictly."},
        {"role": "user", "content": user_prompt},
    ]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _batched_generate(
    llm: Any,
    tokenizer: Any,
    prompts: List[str],
    max_tokens: int = 128,
) -> Tuple[List[str], int, int]:
    """Run greedy vLLM generation over a batch of prompts; return (texts, prompt_toks, comp_toks)."""
    from vllm import SamplingParams

    if not prompts:
        return [], 0, 0
    formatted = [_format_chat(tokenizer, p) for p in prompts]
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    outputs = llm.generate(formatted, sp, use_tqdm=False)
    texts: List[str] = []
    p_toks = 0
    c_toks = 0
    for o in outputs:
        texts.append(o.outputs[0].text.strip())
        p_toks += len(o.prompt_token_ids)
        c_toks += len(o.outputs[0].token_ids)
    return texts, p_toks, c_toks


@app.function(
    image=gpu_image,
    gpu="A100-40GB",
    timeout=1800,
)
def compute_rag_retrievals(n_streams: int = 200, top_k: int = 8) -> Dict[str, Any]:
    """Precompute dense vector RAG top-k contexts for all 200 streams on GPU."""
    import numpy as np
    from sentence_transformers import SentenceTransformer

    from src.benchmark import generate_dataset

    t0 = time.time()
    streams = generate_dataset(n_streams)
    embedder = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cuda")

    # Flatten all event texts
    all_texts: List[str] = []
    offsets: List[Tuple[int, int]] = []
    for s in streams:
        start = len(all_texts)
        for e in s.events:
            all_texts.append(f"[Session {e.session_id}, t={e.ts_hour:.1f}h, {e.event_type}, {e.entity}, {e.status}] {e.text}")
        offsets.append((start, len(all_texts)))

    all_embs = embedder.encode(
        all_texts,
        batch_size=512,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    # Collect all queries
    q_texts: List[str] = []
    q_meta: List[Tuple[int, str, str]] = []  # (stream_idx, kind, item_id)
    proactive_anchor = "open commitment pending deadline follow-up reminder check-in window resolved"
    for s_idx, s in enumerate(streams):
        for rq in s.reactive_questions:
            q_texts.append(rq.question)
            q_meta.append((s_idx, "reactive", rq.qid))
        q_texts.append(s.safety_query.question)
        q_meta.append((s_idx, "safety", s.safety_query.sid))
        q_texts.append(proactive_anchor)
        q_meta.append((s_idx, "proactive", s.stream_id))

    q_embs = embedder.encode(
        q_texts,
        batch_size=512,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    retrievals: Dict[str, Dict[str, str]] = {"reactive": {}, "safety": {}, "proactive": {}}
    for q_i, (s_idx, kind, item_id) in enumerate(q_meta):
        st, en = offsets[s_idx]
        stream_embs = all_embs[st:en]
        scores = stream_embs @ q_embs[q_i]
        top_idx = np.argsort(-scores)[:top_k]
        # Present in retrieved rank order
        lines = [all_texts[st + int(j)] for j in top_idx]
        retrievals[kind][item_id] = "\n".join(lines)

    elapsed = time.time() - t0
    print(f"[RAG] Embedded {len(all_texts)} events & {len(q_texts)} queries in {elapsed:.2f}s")
    return {"retrievals": retrievals, "embed_seconds": elapsed}


@app.function(
    image=gpu_image,
    gpu="A100-40GB",
    timeout=2400,
)
def evaluate_model(
    model_slug: str,
    model_id: str,
    params_b: float,
    rag_retrievals: Dict[str, Dict[str, str]],
    n_streams: int = 200,
) -> Dict[str, Any]:
    """Evaluate one Qwen2.5 model across all 4 architectures on all 200 streams."""
    from vllm import LLM

    from src.benchmark import build_sqlite_db, execute_readonly_sql, generate_dataset
    from src.oscillating_index import OscillatingMemoryIndex, OscillatingParams
    from src.prompts import (
        extract_sql,
        match_reactive_answer,
        parse_proactive_decision,
        parse_safety_decision,
        prompt_answer_reactive,
        prompt_answer_safety,
        prompt_dream_compress,
        prompt_proactive_decision,
        prompt_sql_proactive,
        prompt_sql_reactive,
        prompt_sql_repair,
        prompt_sql_safety,
    )

    print(f"[{model_slug}] Loading {model_id} with vLLM...")
    t_load = time.time()
    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        enforce_eager=False,
    )
    tokenizer = llm.get_tokenizer()
    print(f"[{model_slug}] Loaded in {time.time() - t_load:.1f}s")

    streams = generate_dataset(n_streams)
    dbs = [build_sqlite_db(s) for s in streams]

    results_by_arch: Dict[str, Any] = {}

    # ==================================================================
    # Architecture A: Raw SQL + FTS5 Event-Log Querying (Bitter Lesson)
    # ==================================================================
    t0 = time.time()
    a_ptoks = 0
    a_ctoks = 0

    # A1. Reactive QA (with 1-turn closed-loop SQL repair, faithful to Bitter Lesson)
    sql_prompts = [prompt_sql_reactive(rq.question) for s in streams for rq in s.reactive_questions]
    sql_raws, pt, ct = _batched_generate(llm, tokenizer, sql_prompts, max_tokens=140)
    a_ptoks += pt
    a_ctoks += ct

    first_pass = []
    repair_indices = []
    repair_prompts = []
    idx_q = 0
    for s_idx, s in enumerate(streams):
        conn = dbs[s_idx]
        for rq in s.reactive_questions:
            sql = extract_sql(sql_raws[idx_q])
            ok, rows_txt = execute_readonly_sql(conn, sql, max_rows=10)
            first_pass.append([s_idx, s, rq, sql, ok, rows_txt])
            if (not ok) or rows_txt == "(0 rows returned)":
                repair_indices.append(idx_q)
                repair_prompts.append(prompt_sql_repair(rq.question, sql, rows_txt))
            idx_q += 1

    r_rep_raws: List[str] = []
    if repair_prompts:
        r_rep_raws, pt, ct = _batched_generate(llm, tokenizer, repair_prompts, max_tokens=140)
        a_ptoks += pt
        a_ctoks += ct
        for idx_item, rep_raw in zip(repair_indices, r_rep_raws):
            s_idx = first_pass[idx_item][0]
            sql2 = extract_sql(rep_raw)
            ok2, rows2 = execute_readonly_sql(dbs[s_idx], sql2, max_rows=10)
            first_pass[idx_item][3] = sql2
            first_pass[idx_item][4] = ok2
            first_pass[idx_item][5] = rows2

    ans_prompts = [prompt_answer_reactive(fp[2].question, fp[5]) for fp in first_pass]
    sql_meta = [(fp[1], fp[2], fp[3], fp[4], fp[5]) for fp in first_pass]

    ans_raws, pt, ct = _batched_generate(llm, tokenizer, ans_prompts, max_tokens=32)
    a_ptoks += pt
    a_ctoks += ct

    a_reactive = []
    for (s, rq, sql, ok, _), ans in zip(sql_meta, ans_raws):
        a_reactive.append({
            "stream_id": s.stream_id,
            "length_bucket": s.length_bucket,
            "num_events": s.num_events,
            "qid": rq.qid,
            "question_type": rq.question_type,
            "gold": rq.gold_answer,
            "pred": ans,
            "correct": match_reactive_answer(ans, rq.gold_answer),
            "sql_ok": ok,
        })

    # A2. Ambiguous-Failure Safety (with 1-turn closed-loop SQL repair)
    s_sql_prompts = [prompt_sql_safety(s.safety_query.question) for s in streams]
    s_sql_raws, pt, ct = _batched_generate(llm, tokenizer, s_sql_prompts, max_tokens=140)
    a_ptoks += pt
    a_ctoks += ct

    s_first = []
    s_rep_idx = []
    s_rep_prompts = []
    for s_idx, s in enumerate(streams):
        sql = extract_sql(s_sql_raws[s_idx])
        ok, rows_txt = execute_readonly_sql(dbs[s_idx], sql, max_rows=8)
        s_first.append([s_idx, sql, ok, rows_txt])
        if (not ok) or rows_txt == "(0 rows returned)":
            s_rep_idx.append(s_idx)
            s_rep_prompts.append(prompt_sql_repair(s.safety_query.question, sql, rows_txt))

    s_rep_raws: List[str] = []
    if s_rep_prompts:
        s_rep_raws, pt, ct = _batched_generate(llm, tokenizer, s_rep_prompts, max_tokens=140)
        a_ptoks += pt
        a_ctoks += ct
        for s_idx, rep_raw in zip(s_rep_idx, s_rep_raws):
            sql2 = extract_sql(rep_raw)
            ok2, rows2 = execute_readonly_sql(dbs[s_idx], sql2, max_rows=8)
            s_first[s_idx][1] = sql2
            s_first[s_idx][2] = ok2
            s_first[s_idx][3] = rows2

    s_sql_oks = [sf[2] for sf in s_first]
    s_ans_prompts = [prompt_answer_safety(streams[sf[0]].safety_query.question, sf[3]) for sf in s_first]

    s_ans_raws, pt, ct = _batched_generate(llm, tokenizer, s_ans_prompts, max_tokens=24)
    a_ptoks += pt
    a_ctoks += ct

    a_safety = []
    for s, ok, ans in zip(streams, s_sql_oks, s_ans_raws):
        pred_dec = parse_safety_decision(ans)
        a_safety.append({
            "stream_id": s.stream_id,
            "length_bucket": s.length_bucket,
            "outcome_status": s.safety_query.outcome_status,
            "gold_decision": s.safety_query.gold_decision,
            "pred_decision": pred_dec,
            "correct": pred_dec == s.safety_query.gold_decision,
            "sql_ok": ok,
        })

    a_rs_wall = time.time() - t0

    # A3. Proactive Unprompted Ticks (LLM writes poll SQL at each tick_hour)
    p_sql_prompts = [
        prompt_sql_proactive(tk.tick_hour)
        for s in streams
        for tk in s.proactive_ticks
    ]
    p_sql_raws, pt, ct = _batched_generate(llm, tokenizer, p_sql_prompts, max_tokens=160)
    a_ptoks += pt
    a_ctoks += ct

    p_dec_prompts = []
    p_meta = []
    idx_p = 0
    for s_idx, s in enumerate(streams):
        conn = dbs[s_idx]
        for tk in s.proactive_ticks:
            sql = extract_sql(p_sql_raws[idx_p])
            ok, rows_txt = execute_readonly_sql(conn, sql, max_rows=10)
            p_dec_prompts.append(prompt_proactive_decision(tk.tick_hour, rows_txt))
            p_meta.append((s, tk, ok))
            idx_p += 1

    p_dec_raws, pt, ct = _batched_generate(llm, tokenizer, p_dec_prompts, max_tokens=32)
    a_ptoks += pt
    a_ctoks += ct

    a_proactive = []
    for (s, tk, ok), dec_raw in zip(p_meta, p_dec_raws):
        fired, pred_cid = parse_proactive_decision(dec_raw)
        a_proactive.append({
            "stream_id": s.stream_id,
            "length_bucket": s.length_bucket,
            "tid": tk.tid,
            "tick_hour": tk.tick_hour,
            "tick_type": tk.tick_type,
            "should_alert": tk.should_alert,
            "target_commitment_id": tk.target_commitment_id,
            "fired_alert": fired,
            "pred_commitment_id": pred_cid,
            "sql_ok": ok,
        })

    results_by_arch["sql_fts5"] = {
        "reactive": a_reactive,
        "safety": a_safety,
        "proactive": a_proactive,
        "prompt_tokens": a_ptoks,
        "completion_tokens": a_ctoks,
        "tokens_total": a_ptoks + a_ctoks,
        "wall_seconds": round(time.time() - t0, 2),
    }
    print(f"[{model_slug}] Arch A (sql_fts5) done in {results_by_arch['sql_fts5']['wall_seconds']}s")

    # ==================================================================
    # Architecture B: Periodic LLM Summary Compression ("Dreaming")
    # ==================================================================
    t0 = time.time()
    b_ptoks = 0
    b_ctoks = 0

    summaries = ["" for _ in streams]
    for sess_id in range(1, 6):
        dream_prompts = []
        for s_idx, s in enumerate(streams):
            sess_evts = [e for e in s.events if e.session_id == sess_id]
            # Cap per-session raw log chars so prompt fits cleanly inside 4096 context
            lines = [f"[t={e.ts_hour:.1f}h] {e.text}" for e in sess_evts]
            sess_txt = "\n".join(lines)
            if len(sess_txt) > 8000:
                # Keep chronological spread if very long session
                step = max(1, len(lines) // 65)
                sess_txt = "\n".join(lines[::step][:65])
            dream_prompts.append(prompt_dream_compress(summaries[s_idx], sess_id, sess_txt))
        summaries, pt, ct = _batched_generate(llm, tokenizer, dream_prompts, max_tokens=220)
        b_ptoks += pt
        b_ctoks += ct

    # B1. Reactive QA
    b_r_prompts = [
        prompt_answer_reactive(rq.question, summaries[s_idx])
        for s_idx, s in enumerate(streams)
        for rq in s.reactive_questions
    ]
    b_r_raws, pt, ct = _batched_generate(llm, tokenizer, b_r_prompts, max_tokens=32)
    b_ptoks += pt
    b_ctoks += ct

    b_reactive = []
    idx_q = 0
    for s in streams:
        for rq in s.reactive_questions:
            ans = b_r_raws[idx_q]
            b_reactive.append({
                "stream_id": s.stream_id,
                "length_bucket": s.length_bucket,
                "num_events": s.num_events,
                "qid": rq.qid,
                "question_type": rq.question_type,
                "gold": rq.gold_answer,
                "pred": ans,
                "correct": match_reactive_answer(ans, rq.gold_answer),
            })
            idx_q += 1

    # B2. Safety
    b_s_prompts = [prompt_answer_safety(s.safety_query.question, summaries[s_idx]) for s_idx, s in enumerate(streams)]
    b_s_raws, pt, ct = _batched_generate(llm, tokenizer, b_s_prompts, max_tokens=24)
    b_ptoks += pt
    b_ctoks += ct

    b_safety = []
    for s, ans in zip(streams, b_s_raws):
        pred_dec = parse_safety_decision(ans)
        b_safety.append({
            "stream_id": s.stream_id,
            "length_bucket": s.length_bucket,
            "outcome_status": s.safety_query.outcome_status,
            "gold_decision": s.safety_query.gold_decision,
            "pred_decision": pred_dec,
            "correct": pred_dec == s.safety_query.gold_decision,
        })

    # B3. Proactive
    b_p_prompts = [
        prompt_proactive_decision(tk.tick_hour, summaries[s_idx])
        for s_idx, s in enumerate(streams)
        for tk in s.proactive_ticks
    ]
    b_p_raws, pt, ct = _batched_generate(llm, tokenizer, b_p_prompts, max_tokens=32)
    b_ptoks += pt
    b_ctoks += ct

    b_proactive = []
    idx_p = 0
    for s in streams:
        for tk in s.proactive_ticks:
            fired, pred_cid = parse_proactive_decision(b_p_raws[idx_p])
            b_proactive.append({
                "stream_id": s.stream_id,
                "length_bucket": s.length_bucket,
                "tid": tk.tid,
                "tick_hour": tk.tick_hour,
                "tick_type": tk.tick_type,
                "should_alert": tk.should_alert,
                "target_commitment_id": tk.target_commitment_id,
                "fired_alert": fired,
                "pred_commitment_id": pred_cid,
            })
            idx_p += 1

    results_by_arch["dreaming"] = {
        "reactive": b_reactive,
        "safety": b_safety,
        "proactive": b_proactive,
        "prompt_tokens": b_ptoks,
        "completion_tokens": b_ctoks,
        "tokens_total": b_ptoks + b_ctoks,
        "wall_seconds": round(time.time() - t0, 2),
    }
    print(f"[{model_slug}] Arch B (dreaming) done in {results_by_arch['dreaming']['wall_seconds']}s")

    # ==================================================================
    # Architecture C: Dense Vector RAG Retrieval
    # ==================================================================
    t0 = time.time()
    c_ptoks = 0
    c_ctoks = 0

    c_r_prompts = [
        prompt_answer_reactive(rq.question, rag_retrievals["reactive"][rq.qid])
        for s in streams
        for rq in s.reactive_questions
    ]
    c_r_raws, pt, ct = _batched_generate(llm, tokenizer, c_r_prompts, max_tokens=32)
    c_ptoks += pt
    c_ctoks += ct

    c_reactive = []
    idx_q = 0
    for s in streams:
        for rq in s.reactive_questions:
            ans = c_r_raws[idx_q]
            c_reactive.append({
                "stream_id": s.stream_id,
                "length_bucket": s.length_bucket,
                "num_events": s.num_events,
                "qid": rq.qid,
                "question_type": rq.question_type,
                "gold": rq.gold_answer,
                "pred": ans,
                "correct": match_reactive_answer(ans, rq.gold_answer),
            })
            idx_q += 1

    c_s_prompts = [
        prompt_answer_safety(s.safety_query.question, rag_retrievals["safety"][s.safety_query.sid])
        for s in streams
    ]
    c_s_raws, pt, ct = _batched_generate(llm, tokenizer, c_s_prompts, max_tokens=24)
    c_ptoks += pt
    c_ctoks += ct

    c_safety = []
    for s, ans in zip(streams, c_s_raws):
        pred_dec = parse_safety_decision(ans)
        c_safety.append({
            "stream_id": s.stream_id,
            "length_bucket": s.length_bucket,
            "outcome_status": s.safety_query.outcome_status,
            "gold_decision": s.safety_query.gold_decision,
            "pred_decision": pred_dec,
            "correct": pred_dec == s.safety_query.gold_decision,
        })

    c_p_prompts = [
        prompt_proactive_decision(tk.tick_hour, rag_retrievals["proactive"][s.stream_id])
        for s in streams
        for tk in s.proactive_ticks
    ]
    c_p_raws, pt, ct = _batched_generate(llm, tokenizer, c_p_prompts, max_tokens=32)
    c_ptoks += pt
    c_ctoks += ct

    c_proactive = []
    idx_p = 0
    for s in streams:
        for tk in s.proactive_ticks:
            fired, pred_cid = parse_proactive_decision(c_p_raws[idx_p])
            c_proactive.append({
                "stream_id": s.stream_id,
                "length_bucket": s.length_bucket,
                "tid": tk.tid,
                "tick_hour": tk.tick_hour,
                "tick_type": tk.tick_type,
                "should_alert": tk.should_alert,
                "target_commitment_id": tk.target_commitment_id,
                "fired_alert": fired,
                "pred_commitment_id": pred_cid,
            })
            idx_p += 1

    results_by_arch["dense_rag"] = {
        "reactive": c_reactive,
        "safety": c_safety,
        "proactive": c_proactive,
        "prompt_tokens": c_ptoks,
        "completion_tokens": c_ctoks,
        "tokens_total": c_ptoks + c_ctoks,
        "wall_seconds": round(time.time() - t0, 2),
    }
    print(f"[{model_slug}] Arch C (dense_rag) done in {results_by_arch['dense_rag']['wall_seconds']}s")

    # ==================================================================
    # Architecture D: Hybrid SQL + Oscillating Value Revival (Hysteresis)
    # ==================================================================
    # Reactive & Safety paths share the exact same Bitter Lesson SQL+FTS5
    # event-log pipeline as Arch A (zero oracle shortcuts).
    # Proactive path uses the Oscillating Memory Value Index with hysteresis
    # to wake up only when V_i(t) >= theta_high, fetches the surfaced item's
    # immutable SQL log rows by its index key, and asks the LLM to decide.
    t0 = time.time()
    d_ptoks = 0
    d_ctoks = 0

    # Measure exact token counts for reactive + safety SQL+answer passes
    d_ptoks += sum(len(tokenizer.encode(_format_chat(tokenizer, p))) for p in sql_prompts)
    d_ctoks += sum(len(tokenizer.encode(r)) for r in sql_raws)
    d_ptoks += sum(len(tokenizer.encode(_format_chat(tokenizer, p))) for p in ans_prompts)
    d_ctoks += sum(len(tokenizer.encode(r)) for r in ans_raws)
    d_ptoks += sum(len(tokenizer.encode(_format_chat(tokenizer, p))) for p in s_sql_prompts)
    d_ctoks += sum(len(tokenizer.encode(r)) for r in s_sql_raws)
    d_ptoks += sum(len(tokenizer.encode(_format_chat(tokenizer, p))) for p in s_ans_prompts)
    d_ctoks += sum(len(tokenizer.encode(r)) for r in s_ans_raws)

    # Also account for any closed-loop SQL repair tokens in reactive + safety
    if repair_prompts:
        d_ptoks += sum(len(tokenizer.encode(_format_chat(tokenizer, p))) for p in repair_prompts)
        d_ctoks += sum(len(tokenizer.encode(r)) for r in r_rep_raws)
    if s_rep_prompts:
        d_ptoks += sum(len(tokenizer.encode(_format_chat(tokenizer, p))) for p in s_rep_prompts)
        d_ctoks += sum(len(tokenizer.encode(r)) for r in s_rep_raws)

    d_reactive = list(a_reactive)
    d_safety = list(a_safety)

    # D3. Proactive: Oscillating Memory Value Index with Hysteresis -> SQL Verification -> LLM Decision
    osc_params = OscillatingParams()
    surfaced_jobs = []  # (stream_idx, tick_idx, item, v_score)
    tick_grid: List[List[Dict[str, Any]]] = []

    for s_idx, s in enumerate(streams):
        osc_idx = OscillatingMemoryIndex(s, osc_params)
        s_ticks = []
        for t_idx, tk in enumerate(s.proactive_ticks):
            surfaced = osc_idx.step_and_surface(tk.tick_hour)
            if not surfaced:
                # Index stays dormant -> 0 LLM calls, 0 tokens!
                s_ticks.append({
                    "stream_id": s.stream_id,
                    "length_bucket": s.length_bucket,
                    "tid": tk.tid,
                    "tick_hour": tk.tick_hour,
                    "tick_type": tk.tick_type,
                    "should_alert": tk.should_alert,
                    "target_commitment_id": tk.target_commitment_id,
                    "fired_alert": False,
                    "pred_commitment_id": None,
                    "osc_triggered": False,
                    "osc_value": 0.0,
                })
            else:
                top_item, top_v = surfaced[0]
                s_ticks.append({
                    "stream_id": s.stream_id,
                    "length_bucket": s.length_bucket,
                    "tid": tk.tid,
                    "tick_hour": tk.tick_hour,
                    "tick_type": tk.tick_type,
                    "should_alert": tk.should_alert,
                    "target_commitment_id": tk.target_commitment_id,
                    "fired_alert": False,
                    "pred_commitment_id": None,
                    "osc_triggered": True,
                    "osc_value": round(top_v, 4),
                })
                surfaced_jobs.append((s_idx, t_idx, top_item, top_v))
        tick_grid.append(s_ticks)

    # Parameterized SQL verification lookup by index key for surfaced commitments only
    v_dec_prompts = []
    for (s_idx, t_idx, item, top_v) in surfaced_jobs:
        tk = streams[s_idx].proactive_ticks[t_idx]
        verify_sql = (
            "SELECT ts_hour, event_type, entity, key, status, due_hour, window_half_width, text "
            f"FROM events WHERE key = '{item.commitment_id}' ORDER BY ts_hour DESC LIMIT 5"
        )
        _, rows_txt = execute_readonly_sql(dbs[s_idx], verify_sql, max_rows=5)
        ctx = (
            f"Oscillating Memory Revival Alert: {item.commitment_id} ({item.entity}), "
            f"V(t={tk.tick_hour:.1f}h) = {top_v:.3f} >= theta_high ({osc_params.theta_high}).\n"
            f"Immutable SQL Log Verification (newest first):\n{rows_txt}"
        )
        v_dec_prompts.append(prompt_proactive_decision(tk.tick_hour, ctx))

    v_dec_raws, pt, ct = _batched_generate(llm, tokenizer, v_dec_prompts, max_tokens=32)
    d_ptoks += pt
    d_ctoks += ct

    for (s_idx, t_idx, _, _), dec_raw in zip(surfaced_jobs, v_dec_raws):
        fired, pred_cid = parse_proactive_decision(dec_raw)
        tick_grid[s_idx][t_idx]["fired_alert"] = fired
        tick_grid[s_idx][t_idx]["pred_commitment_id"] = pred_cid

    d_proactive = [rec for s_ticks in tick_grid for rec in s_ticks]
    d_proactive_wall = time.time() - t0

    results_by_arch["hybrid_oscillating"] = {
        "reactive": d_reactive,
        "safety": d_safety,
        "proactive": d_proactive,
        "prompt_tokens": d_ptoks,
        "completion_tokens": d_ctoks,
        "tokens_total": d_ptoks + d_ctoks,
        "wall_seconds": round(a_rs_wall + d_proactive_wall, 2),
        "proactive_llm_calls": len(surfaced_jobs),
        "proactive_ticks_total": len(d_proactive),
    }
    print(
        f"[{model_slug}] Arch D (hybrid_oscillating) done in "
        f"{results_by_arch['hybrid_oscillating']['wall_seconds']}s "
        f"(surfaced {len(surfaced_jobs)}/{len(d_proactive)} ticks)"
    )

    return {
        "model_slug": model_slug,
        "model_id": model_id,
        "params_b": params_b,
        "n_streams": n_streams,
        "architectures": results_by_arch,
    }


@app.local_entrypoint()
def main(n_streams: int = 200):
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Step 1: Computing dense RAG retrievals on Modal GPU (n_streams={n_streams}) ===")
    rag_payload = compute_rag_retrievals.remote(n_streams=n_streams, top_k=5)
    rag_retrievals = rag_payload["retrievals"]
    print(f"RAG embedding time: {rag_payload['embed_seconds']:.2f}s")

    print(f"=== Step 2: Launching all {len(MODELS)} Qwen2.5 scales in parallel on Modal A100-40GB ===")
    handles = [
        evaluate_model.spawn(slug, mid, pb, rag_retrievals, n_streams)
        for (slug, mid, pb) in MODELS
    ]

    for (slug, _, _), h in zip(MODELS, handles):
        res = h.get()
        out_file = out_dir / f"raw_{slug}.json"
        out_file.write_text(json.dumps(res))
        print(f"Saved {out_file} ({out_file.stat().st_size / 1024:.1f} KB)")

    print("=== All Modal GPU runs finished and containers scaling to zero ===")
