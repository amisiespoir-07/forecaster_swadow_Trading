"""Local test UI for Phases 1-4. Run: .venv\\Scripts\\python -m streamlit run ui/app.py

Every tab calls the real project code; nothing here has its own logic worth testing.
"""

import asyncio
import ctypes
import sys
from datetime import UTC, datetime, time, timedelta

import httpx
import streamlit as st
from sqlalchemy import create_engine, text

from forecaster.agent.loop import db_tools, run_agent, save_forecast
from forecaster.config import Settings
from forecaster.ingest.crawler import SITES, Crawler
from forecaster.ingest.markets import MANIFOLD
from forecaster.ingest.news import NewsClient, store_documents
from forecaster.llm.gateway import CallRecord, Gateway, LLMError, record_call
from forecaster.lock.store import verify_forecast
from forecaster.retrieval.asof import search
from forecaster.scoring.metrics import brier, log_loss
from forecaster.startup import StartupError, run_startup_checks

MODEL_GB, KEEP_FREE_GB = 6.3, 3.0  # same rule as model_benchmark: leave 3 GB for your apps

settings = Settings()
engine = st.cache_resource(lambda: create_engine(settings.database_url))()


def free_ram_gb() -> float:
    if sys.platform != "win32":  # shortcut: Windows only, like model_benchmark
        return 99.0

    class Mem(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("tp", "ap", "tf", "af", "tv", "av", "ae")
        ]

    m = Mem()
    m.len = ctypes.sizeof(Mem)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))  # type: ignore[attr-defined]
    return float(m.ap) / 1024**3


def as_of_input(key: str) -> datetime:
    c1, c2 = st.columns(2)
    d = c1.date_input("As of (UTC date)", datetime.now(UTC).date(), key=f"{key}d")
    t = c2.time_input("time", time(23, 59), key=f"{key}t")
    # never in the future: the database refuses to lock a forecast with as_of > locked_at
    return min(datetime.combine(d, t, tzinfo=UTC), datetime.now(UTC))


st.set_page_config("Forecaster test bench", layout="wide")
st.title("Forecaster test bench")
health, ingest, find, agent, locked = st.tabs(
    ["1 Health", "3 Ingest", "3 Search", "4 Agent", "2 Locked forecasts"]
)

with health:
    if st.button("Run startup checks"):
        try:

            async def checks() -> None:
                async with httpx.AsyncClient(trust_env=False) as http:  # local Ollama: no proxy
                    await run_startup_checks(settings, http)

            asyncio.run(checks())
            st.success("Secrets and Ollama models OK")
        except StartupError as e:
            st.error(str(e))
    st.write(f"Free RAM: {free_ram_gb():.1f} GB")
    st.subheader("Scoring")
    p = st.slider("Forecast p", 0.0, 1.0, 0.7)
    y = st.radio("Outcome", [1, 0], horizontal=True)
    st.write(f"Brier {brier(p, y):.4f} · log loss {log_loss(p, y):.4f}")
    try:
        with engine.connect() as c:
            counts = {
                t: c.execute(text(f"SELECT count(*) FROM {t}")).scalar_one()  # noqa: S608
                for t in ("questions", "documents", "forecasts", "traces", "llm_calls")
            }
        st.write("Database rows", counts)
    except Exception as e:
        st.error(f"Database not reachable: {e}. Start Docker Desktop, then `make up`.")
        st.stop()  # every other tab needs the database

with ingest:
    st.caption("Live and polite: robots.txt, 5 s between requests to a site, daily cap.")
    site = st.selectbox("Site", SITES, format_func=lambda s: s.name)
    n = st.number_input("Items", 1, 20, 3)
    if st.button("Crawl and store"):
        with st.spinner("Crawling (about 5 s per page)..."):

            async def crawl() -> list:  # type: ignore[type-arg]
                async with httpx.AsyncClient(timeout=30) as http:
                    return await Crawler(http, max_items=int(n)).crawl(site)

            arts = asyncio.run(crawl())
            with engine.begin() as c:
                added = store_documents(c, arts, datetime.now(UTC))
        st.success(f"Fetched {len(arts)}, stored {added} new")
        st.dataframe([{"title": a.title, "published": a.published_at, "url": a.url} for a in arts])
    term = st.text_input("Manifold market search", "ECB")
    if st.button("Fetch markets and store"):

        async def markets() -> list:  # type: ignore[type-arg]
            async with httpx.AsyncClient(timeout=30) as http:
                return await NewsClient(http, daily_quota=50, source=MANIFOLD).search(term)

        arts = asyncio.run(markets())
        with engine.begin() as c:
            added = store_documents(c, arts, datetime.now(UTC))
        st.success(f"Fetched {len(arts)}, stored {added} new")
        st.dataframe([{"title": a.title, "text": a.text} for a in arts])

with find:
    q = st.text_input("Query", "interest rates")
    when = as_of_input("s")
    st.caption("Move 'as of' back in time: newer documents must disappear (no look-ahead).")
    if q:
        with engine.connect() as c:
            hits = search(c, q, when, k=20)  # keyword only until documents have embeddings
        st.dataframe(
            [
                {
                    "id": h.document_id,
                    "source": h.source,
                    "published": h.published_at,
                    "title": h.title,
                    "snippet": h.snippet,
                }
                for h in hits
            ]
        )

with agent:
    question = st.text_input("Question", "Will the ECB cut its deposit rate at its next meeting?")
    qid = st.text_input("Question id", "ecb-next-meeting")
    model = st.selectbox("Model", settings.model_list)
    when = as_of_input("a")
    ram = free_ram_gb()
    need = MODEL_GB + KEEP_FREE_GB
    st.write(f"Free RAM {ram:.1f} GB; need about {need:.1f} GB to load {model} safely.")
    force = st.checkbox("Model is already loaded in Ollama (skip the RAM check)")
    if st.button("Run agent and lock forecast", disabled=ram < need and not force):
        calls: list[CallRecord] = []

        async def go():  # type: ignore[no-untyped-def]
            async with httpx.AsyncClient(trust_env=False) as http:  # local Ollama: no proxy
                gw = Gateway(
                    http,
                    base_url=settings.ollama_url,
                    allowed_models=settings.model_list,
                    token_budget=60_000,
                    on_call=calls.append,
                    timeout_s=600,  # qwen3:8b can think for over 2 minutes per step on this laptop
                )
                return await run_agent(question, when, gw, model, db_tools(engine, when))

        try:
            with st.spinner("Thinking (a few minutes on CPU)..."):
                result = asyncio.run(go())
        except (LLMError, ValueError) as e:
            st.error(f"{type(e).__name__}: {e}")
            st.stop()
        with engine.begin() as c:
            c.execute(
                text(
                    "INSERT INTO questions (id, text, resolution_rule, close_at) "
                    "VALUES (:i, :t, 'manual', :c) ON CONFLICT DO NOTHING"
                ),
                {"i": qid, "t": question, "c": when + timedelta(days=30)},
            )
            lf = save_forecast(c, qid, when, model, result)
            trace = c.execute(text("SELECT trace_id FROM forecasts WHERE id=:i"), {"i": lf.id})
            trace_id = trace.scalar_one()
            for rec in calls:
                record_call(c, rec, trace_id)
        st.metric("Probability", f"{result.forecast.probability:.0%}")
        st.write(result.forecast.rationale)
        st.success(f"Locked forecast #{lf.id} (sha256 {lf.sha256[:12]}...)")
        st.json(result.steps, expanded=False)

with locked:
    with engine.connect() as c:
        rows = c.execute(
            text(
                "SELECT f.id, f.question_id, f.p, f.model, f.as_of, f.locked_at, t.steps "
                "FROM forecasts f LEFT JOIN traces t ON t.id = f.trace_id ORDER BY f.id DESC"
            )
        ).all()
        for r in rows:
            ok = verify_forecast(c, r.id)
            with st.expander(
                f"#{r.id} {r.question_id}: {r.p:.0%} {'✅ verified' if ok else '❌ TAMPERED'}"
            ):
                st.write({"model": r.model, "as_of": r.as_of, "locked_at": r.locked_at})
                st.json(r.steps or [], expanded=False)
    if not rows:
        st.info("No forecasts yet: run the agent tab.")
