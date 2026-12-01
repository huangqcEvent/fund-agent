"""私募 AI 专家 FastAPI 接口（阶段 4A）。"""

import time
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from fund_agent.config import PROJECT_ROOT, get_settings, resolve_project_path
from fund_agent.core.llm import build_llm
from fund_agent.domains.analytics.csv_repository import CsvFundDataRepository
from fund_agent.domains.sales.checkpoint import sales_checkpointer
from fund_agent.domains.sales.compare import (
    CompareService,
    build_compare_query_parser,
)
from fund_agent.domains.sales.knowledge import retrieve_sales_knowledge
from fund_agent.domains.sales.recommend import RecommendService
from fund_agent.domains.sales.recommend_agent import RecommendationAgent
from fund_agent.domains.sales.data_source import build_product_repository
from fund_agent.domains.sales.sales_talk import SalesTalkService
from fund_agent.domains.sales.single_query import (
    SalesProductService,
    build_product_query_parser,
)
from fund_agent.domains.sales.graph import build_default_sales_graph
from fund_agent.domains.sales.tools import build_sales_tools

load_dotenv(dotenv_path=PROJECT_ROOT / ".env")
WEB_DIR = Path(__file__).parent / "web"


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    answer: str
    intent: str
    trace: dict
    state: dict
    latency_ms: float


def build_runtime_graph(checkpointer):
    """构建一次完整的销售助手图。"""
    settings = get_settings()
    llm = build_llm(settings)
    market_dir = resolve_project_path(settings.market_data_dir)
    analytics_repo = CsvFundDataRepository(market_dir)
    product_repo, data_source = build_product_repository(settings)
    product_query_parser = build_product_query_parser(llm)
    service = SalesProductService(
        product_repo,
        analytics_repo,
        retrieve_sales_knowledge,
        product_query_parser,
    )
    compare_service = CompareService(
        product_repo,
        retrieve_sales_knowledge,
        build_compare_query_parser(llm),
    )
    recommend_service = RecommendService(
        product_repo,
        retrieve_sales_knowledge,
    )
    recommend_agent = RecommendationAgent(
        llm,
        build_sales_tools(
            product_repo,
            analytics_repo,
            retrieve_sales_knowledge,
        ),
        product_repo,
        retrieve_sales_knowledge,
        recommend_service,
    )
    sales_service = SalesTalkService(
        product_repo,
        retrieve_sales_knowledge,
        llm,
        product_query_parser,
    )
    graph = build_default_sales_graph(
        llm,
        checkpointer,
        single_handler=service.handle_single,
        compare_handler=compare_service.handle_compare,
        recommend_handler=recommend_agent.handle_recommend,
        sales_handler=sales_service.handle_sales,
    )
    return graph, data_source


def create_app(graph=None) -> FastAPI:
    """创建 API；graph 可注入，方便测试。"""

    @asynccontextmanager
    async def lifespan(app):
        if app.state.external_graph is not None:
            app.state.graph = app.state.external_graph
            app.state.checkpointer_mode = "injected"
            app.state.data_source = "injected"
            yield
            return
        with sales_checkpointer() as (checkpointer, mode):
            app.state.graph, app.state.data_source = build_runtime_graph(checkpointer)
            app.state.checkpointer_mode = mode
            yield

    app = FastAPI(title="私募 AI 专家", lifespan=lifespan)
    app.state.external_graph = graph
    app.state.graph = graph
    app.state.checkpointer_mode = "injected" if graph is not None else "unknown"
    app.state.data_source = "injected" if graph is not None else "unknown"
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB_DIR / "index.html")

    def get_graph():
        if app.state.graph is None:
            raise RuntimeError("graph not initialized; start the app with lifespan")
        return app.state.graph

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "checkpointer": app.state.checkpointer_mode,
            "data_source": app.state.data_source,
        }

    @app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest):
        active_graph = get_graph()
        started = time.perf_counter()
        state = active_graph.invoke(
            {"messages": [HumanMessage(content=request.message)]},
            {"configurable": {"thread_id": request.session_id}},
        )
        answer = state["messages"][-1].content
        trace = {
            "rewritten_query": state.get("rewritten_query"),
            "missing_fields": state.get("missing_fields", []),
            "tool_events": state.get("tool_events", []),
            "sources": state.get("sources", []),
        }
        summary_state = {
            "current_intent": state.get("current_intent"),
            "clarification_pending": state.get("clarification_pending", False),
            "current_client_profile": state.get("current_client_profile", {}),
            "branch_result": state.get("branch_result", ""),
        }
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        return ChatResponse(
            answer=answer,
            intent=state.get("current_intent", "clarify"),
            trace=trace,
            state=summary_state,
            latency_ms=latency_ms,
        )

    return app


app = create_app()


def run() -> None:
    """一键启动 API 服务。"""
    import uvicorn

    uvicorn.run(
        "fund_agent.domains.sales.api:app",
        host="127.0.0.1",
        port=8000,
    )
