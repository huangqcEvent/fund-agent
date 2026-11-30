"""私募 AI 专家 FastAPI 接口（阶段 4A）。"""

from dotenv import load_dotenv
from fastapi import FastAPI
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel

from fund_agent.config import PROJECT_ROOT, get_settings
from fund_agent.core.llm import build_llm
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
            graph_holder["graph"] = build_default_sales_graph(
                build_llm(settings), MemorySaver()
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
