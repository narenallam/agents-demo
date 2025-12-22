"""
Multi-Agent Collaboration Pattern (LangGraph 1.0)

This demonstrates multiple agents working together:
- Router agent that directs queries to appropriate specialists
- Multiple specialist agents
- Supervisor pattern for quality control
- LangGraph for coordination

LangGraph 1.0 Features:
- StateGraph: Graph-based workflow orchestration
- Conditional edges: Dynamic routing based on state
- Type-safe state: Using Literal types for routes
- Multi-agent coordination: Supervisor review pattern
"""

import os
from dotenv import load_dotenv
from langchain.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict, Literal, Optional
from gemini_helpers import get_gemini_llm

# Load environment variables
load_dotenv()


# Define state
class MultiAgentState(TypedDict):
    """State for multi-agent collaboration"""

    query: str
    route: str
    specialist_response: str
    supervisor_feedback: str
    final_answer: str
    needs_revision: bool


# Specialist agent tools
@tool
def code_specialist(query: str) -> str:
    """Specialist in programming and code-related questions"""
    code_kb = {
        "python": "Python: Use 'def' for functions, 'class' for classes, indentation matters",
        "javascript": "JavaScript: Use 'function' or arrow functions '=>', async/await for promises",
        "langchain": "LangChain: Use chains, agents, and tools to build LLM applications",
    }

    for key, value in code_kb.items():
        if key in query.lower():
            return f"Code Expert: {value}"

    return "Code Expert: General advice - write clean, testable code with good documentation"


@tool
def data_specialist(query: str) -> str:
    """Specialist in data analysis and statistics"""
    return "Data Expert: For data analysis, consider using pandas for manipulation, matplotlib/seaborn for visualization, and scikit-learn for ML models"


@tool
def general_specialist(query: str) -> str:
    """General knowledge specialist"""
    return f"General Expert: Based on your query '{query}', I recommend researching the topic thoroughly and considering multiple perspectives"


class MultiAgentSystem:
    """Multi-agent system with router, specialists, and supervisor"""

    def __init__(self, llm, checkpointer: Optional[MemorySaver] = None):
        self.llm = llm
        self.checkpointer = checkpointer
        self.specialists = {
            "code": code_specialist,
            "data": data_specialist,
            "general": general_specialist,
        }

        # Build workflow
        self.workflow = self._build_workflow()

    def _build_workflow(self):
        """Build the multi-agent workflow"""
        workflow = StateGraph(MultiAgentState)

        # Add nodes
        workflow.add_node("router", self.route_query)
        workflow.add_node("specialist", self.specialist_response)
        workflow.add_node("supervisor", self.supervisor_review)
        workflow.add_node("revise", self.revise_response)
        workflow.add_node("finalize", self.finalize_answer)

        # Define flow
        workflow.set_entry_point("router")
        workflow.add_edge("router", "specialist")
        workflow.add_edge("specialist", "supervisor")
        workflow.add_conditional_edges(
            "supervisor",
            self.needs_revision_check,
            {"revise": "revise", "finalize": "finalize"},
        )
        workflow.add_edge("revise", "finalize")
        workflow.add_edge("finalize", END)

        # Compile with optional checkpointing (LangGraph 1.0)
        return workflow.compile(checkpointer=self.checkpointer)

    def route_query(self, state: MultiAgentState) -> MultiAgentState:
        """Route the query to appropriate specialist"""
        query = state["query"]

        print(f"\n{'=' * 80}")
        print("🔀 ROUTER AGENT")
        print(f"{'=' * 80}")
        print(f"Query: {query}\n")

        # Use LLM to determine route
        prompt = f"""You are a router. Determine which specialist should handle this query.

Specialists:
- code: Programming, software development, coding questions
- data: Data analysis, statistics, machine learning
- general: General knowledge, other topics

Query: {query}

Which specialist? (respond with only: code, data, or general):"""

        response = self.llm.invoke(prompt)
        route = response.content.strip().lower()

        # Validate route
        if route not in self.specialists:
            route = "general"

        print(f"📍 Routing to: {route.upper()} specialist\n")

        return {"route": route}

    def specialist_response(self, state: MultiAgentState) -> MultiAgentState:
        """Get response from the specialized agent"""
        route = state["route"]
        query = state["query"]

        print(f"{'=' * 80}")
        print(f"👨‍🔬 {route.upper()} SPECIALIST")
        print(f"{'=' * 80}\n")

        specialist = self.specialists[route]
        response = specialist.invoke(query)

        print(f"Response: {response}\n")

        return {"specialist_response": response}

    def supervisor_review(self, state: MultiAgentState) -> MultiAgentState:
        """Supervisor reviews the specialist response"""
        specialist_response = state["specialist_response"]
        query = state["query"]

        print(f"{'=' * 80}")
        print("👔 SUPERVISOR REVIEW")
        print(f"{'=' * 80}\n")

        # Use LLM to review quality
        prompt = f"""You are a quality supervisor. Review this response for accuracy and completeness.

Original Query: {query}
Specialist Response: {specialist_response}

Is this response:
1. Accurate?
2. Complete?
3. Helpful?

Provide feedback (respond with 'APPROVED' or explain what needs improvement):"""

        response = self.llm.invoke(prompt)
        feedback = response.content

        needs_revision = "approved" not in feedback.lower()

        if needs_revision:
            print(f"⚠️  Needs revision: {feedback}\n")
        else:
            print("✅ APPROVED\n")

        return {"supervisor_feedback": feedback, "needs_revision": needs_revision}

    def needs_revision_check(
        self, state: MultiAgentState
    ) -> Literal["revise", "finalize"]:
        """Check if revision is needed"""
        return "revise" if state.get("needs_revision", False) else "finalize"

    def revise_response(self, state: MultiAgentState) -> MultiAgentState:
        """Revise the response based on supervisor feedback"""
        original = state["specialist_response"]
        feedback = state["supervisor_feedback"]

        print(f"{'=' * 80}")
        print("✏️  REVISION")
        print(f"{'=' * 80}\n")

        revised = f"{original}\n\nRevised based on feedback: {feedback}"
        print("Revised response prepared\n")

        return {"specialist_response": revised}

    def finalize_answer(self, state: MultiAgentState) -> MultiAgentState:
        """Finalize the answer"""
        final_answer = state["specialist_response"]

        print(f"{'=' * 80}")
        print("✅ FINAL ANSWER")
        print(f"{'=' * 80}")
        print(f"{final_answer}\n")

        return {"final_answer": final_answer}

    def run(self, query: str) -> str:
        """Run the multi-agent system"""
        initial_state = {
            "query": query,
            "route": "",
            "specialist_response": "",
            "supervisor_feedback": "",
            "final_answer": "",
            "needs_revision": False,
        }

        final_state = self.workflow.invoke(initial_state)
        return final_state["final_answer"]


def main():
    """Run the multi-agent system"""

    # Initialize LLM (using Gemini API)
    llm = get_gemini_llm(temperature=0.3, model="gemini-pro")

    # Create multi-agent system
    system = MultiAgentSystem(llm)

    # Test queries
    queries = [
        "How do I create a function in Python?",
        "What's the best way to visualize data?",
        "Tell me about machine learning",
    ]

    print("\n" + "=" * 80)
    print("MULTI-AGENT COLLABORATION DEMO")
    print("=" * 80)

    for query in queries:
        print(f"\n\n{'#' * 80}")
        print(f"QUERY: {query}")
        print(f"{'#' * 80}\n")

        result = system.run(query)

        print(f"\n{'─' * 80}")
        print("COMPLETED!")
        print(f"{'─' * 80}\n")


if __name__ == "__main__":
    main()
