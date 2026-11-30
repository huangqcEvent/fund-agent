"""私募 AI 专家 FastAPI 接口（阶段 4A）。"""

from dotenv import load_dotenv
from fastapi import FastAPI
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel

from fund_agent.config import PROJECT_ROOT, get_settings, resolve_project_path
from fund_agent.core.llm import build_llm
from fund_agent.domains.analytics.csv_repository import CsvFundDataRepository
from fund_agent.domains.sales.compare import (
    CompareService,
    build_compare_query_parser,
)
from fund_agent.domains.sales.knowledge import retrieve_sales_knowledge
from fund_agent.domains.sales.recommend import RecommendService
from fund_agent.domains.sales.repository import SalesProductRepository
from fund_agent.domains.sales.sales_talk import SalesTalkService
from fund_agent.domains.sales.single_query import (
    SalesProductService,
    build_product_query_parser,
)
from fund_agent.domains.sales.graph import build_default_sales_graph

load_dotenv(dotenv_path=PROJECT_ROOT / ".env")


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    answer: str
    intent: str
    trace: dict
    state: dict


def create_app(graph=None) -> FastAPI:
    """创建 API；graph 可注入，方便测试。"""
    graph_holder = {"graph": graph}

    def get_graph():
        # 延迟构建：导入 app 时不需要 API key，第一次聊天时才创建默认图。
        if graph_holder["graph"] is None:
            settings = get_settings()
            llm = build_llm(settings)
            market_dir = resolve_project_path(settings.market_data_dir)
            analytics_repo = CsvFundDataRepository(market_dir)
            product_repo = SalesProductRepository(market_dir)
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
            sales_service = SalesTalkService(
                product_repo,
                retrieve_sales_knowledge,
                llm,
                product_query_parser,
            )
            graph_holder["graph"] = build_default_sales_graph(
                llm,
                MemorySaver(),
                single_handler=service.handle_single,
                compare_handler=compare_service.handle_compare,
                recommend_handler=recommend_service.handle_recommend,
                sales_handler=sales_service.handle_sales,
            )
        return graph_holder["graph"]

    app = FastAPI(title="私募 AI 专家")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest):
        active_graph = get_graph()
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
        return ChatResponse(
            answer=answer,
            intent=state.get("current_intent", "clarify"),
            trace=trace,
            state=summary_state,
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
