"""
Planner-Executor-Reflector Agent Pattern (LangGraph 1.0)

This demonstrates a sophisticated agent that:
- Plans a sequence of steps to accomplish a goal
- Executes each step
- Reflects on results and replans if needed
- Uses LangGraph for complex state management

LangGraph 1.0 Features:
- StateGraph with TypedDict: Type-safe state management
- Conditional routing: Dynamic flow based on state
- Reflection pattern: Self-improvement through iteration
- Optional persistence: Can save and resume workflows
"""

import os
from dotenv import load_dotenv
from langchain.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict, Annotated, List, Optional
import operator
from gemini_helpers import get_gemini_llm

# Load environment variables
load_dotenv()


# Define the planner state
class PlannerState(TypedDict):
    """State for the planner-executor workflow"""

    goal: str
    plan: Annotated[List[str], operator.add]
    current_step: int
    executed_steps: Annotated[List[dict], operator.add]
    reflection: str
    replan_needed: bool
    final_result: str


# Tools available to the executor
@tool
def search_information(query: str) -> str:
    """Search for information (simulated)"""
    knowledge_base = {
        "weather": "The weather today is sunny with a high of 75°F",
        "time": "The current time is 4:20 PM",
        "langchain": "LangChain is a framework for building LLM applications",
        "python": "Python is a versatile programming language",
        "ai": "AI (Artificial Intelligence) is the simulation of human intelligence by machines",
    }

    for key, value in knowledge_base.items():
        if key in query.lower():
            return value

    return f"No information found for: {query}"


@tool
def perform_calculation(expression: str) -> str:
    """Perform mathematical calculations"""
    try:
        result = eval(expression)
        return f"Result: {result}"
    except Exception as e:
        return f"Calculation failed: {str(e)}"


@tool
def format_output(data: str) -> str:
    """Format data into a structured output"""
    lines = data.split(".")
    formatted = "\n".join([f"• {line.strip()}" for line in lines if line.strip()])
    return f"Formatted Output:\n{formatted}"


class PlannerAgent:
    """Planner agent that creates plans, executes them, and reflects on results"""

    def __init__(self, llm, checkpointer: Optional[MemorySaver] = None):
        self.llm = llm
        self.checkpointer = checkpointer
        self.tools = {
            "search": search_information,
            "calculate": perform_calculation,
            "format": format_output,
        }

        # Build the workflow
        self.workflow = self._build_workflow()

    def _build_workflow(self):
        """Build the LangGraph workflow"""
        workflow = StateGraph(PlannerState)

        # Add nodes
        workflow.add_node("plan", self.create_plan)
        workflow.add_node("execute_step", self.execute_step)
        workflow.add_node("reflect", self.reflect_on_progress)
        workflow.add_node("finalize", self.finalize_result)

        # Define the flow
        workflow.set_entry_point("plan")
        workflow.add_edge("plan", "execute_step")
        workflow.add_conditional_edges(
            "execute_step",
            self.should_continue_execution,
            {"reflect": "reflect", "finalize": "finalize"},
        )
        workflow.add_conditional_edges(
            "reflect",
            self.should_replan,
            {"replan": "plan", "continue": "execute_step"},
        )
        workflow.add_edge("finalize", END)

        # Compile with optional checkpointing (LangGraph 1.0)
        return workflow.compile(checkpointer=self.checkpointer)

    def create_plan(self, state: PlannerState) -> PlannerState:
        """Create or recreate a plan to achieve the goal"""
        goal = state["goal"]

        print(f"\n{'=' * 80}")
        print("📋 PLANNING PHASE")
        print(f"{'=' * 80}")
        print(f"Goal: {goal}\n")

        # Check if replanning
        if state.get("replan_needed"):
            print("🔄 Replanning based on reflection...")
            context = f"\nPrevious attempts:\n{state.get('reflection', '')}"
        else:
            print("🆕 Creating initial plan...")
            context = ""

        # Use LLM to create plan
        prompt = f"""You are a task planner. Create a step-by-step plan to achieve this goal.
Available tools: search (for information), calculate (for math), format (for output)

Goal: {goal}{context}

Create a numbered plan (3-5 steps maximum):"""

        response = self.llm.invoke(prompt)
        plan_text = response.content

        # Parse the plan
        steps = []
        for line in plan_text.split("\n"):
            line = line.strip()
            if line and (line[0].isdigit() or line.startswith("-")):
                step = (
                    line.split(".", 1)[-1].strip() if "." in line else line.lstrip("- ")
                )
                steps.append(step)

        print(f"\n✅ Plan created with {len(steps)} steps:")
        for i, step in enumerate(steps, 1):
            print(f"  {i}. {step}")
        print()

        return {"plan": steps, "current_step": 0, "replan_needed": False}

    def execute_step(self, state: PlannerState) -> PlannerState:
        """Execute the current step of the plan"""
        plan = state["plan"]
        current_step = state["current_step"]

        if current_step >= len(plan):
            return state

        step = plan[current_step]

        print(f"{'=' * 80}")
        print(f"⚙️  EXECUTING STEP {current_step + 1}/{len(plan)}")
        print(f"{'=' * 80}")
        print(f"Step: {step}\n")

        # Determine which tool to use
        step_lower = step.lower()

        if (
            "search" in step_lower
            or "find" in step_lower
            or "information" in step_lower
        ):
            tool = self.tools["search"]
            result = tool.invoke(step)
        elif (
            "calculate" in step_lower
            or "math" in step_lower
            or any(op in step for op in ["+", "-", "*", "/", "="])
        ):
            tool = self.tools["calculate"]
            result = tool.invoke(step)
        elif "format" in step_lower:
            # Get previous results
            prev_results = [s["result"] for s in state.get("executed_steps", [])]
            data = " ".join(prev_results)
            tool = self.tools["format"]
            result = tool.invoke(data)
        else:
            # Default to search
            tool = self.tools["search"]
            result = tool.invoke(step)

        print(f"Result: {result}\n")

        # Record the execution
        execution_record = {
            "step_number": current_step + 1,
            "step": step,
            "result": result,
        }

        return {"current_step": current_step + 1, "executed_steps": [execution_record]}

    def should_continue_execution(self, state: PlannerState) -> str:
        """Decide whether to continue execution or reflect"""
        current_step = state["current_step"]
        plan_length = len(state["plan"])

        # If we've completed all steps, move to reflection
        if current_step >= plan_length:
            return "reflect"

        # If we're midway through, reflect every 2 steps
        if current_step > 0 and current_step % 2 == 0:
            return "reflect"

        # Otherwise, finalize
        return "finalize"

    def reflect_on_progress(self, state: PlannerState) -> PlannerState:
        """Reflect on the progress and decide if replanning is needed"""
        executed_steps = state.get("executed_steps", [])
        goal = state["goal"]

        print(f"{'=' * 80}")
        print("🤔 REFLECTION PHASE")
        print(f"{'=' * 80}\n")

        # Summarize what's been done
        summary = "\n".join(
            [
                f"Step {s['step_number']}: {s['step']} → {s['result']}"
                for s in executed_steps
            ]
        )

        # Use LLM to reflect
        prompt = f"""Reflect on the progress toward the goal.

Goal: {goal}

Executed steps:
{summary}

Questions:
1. Are we making progress toward the goal?
2. Do we need to adjust the plan?
3. What should we do next?

Reflection:"""

        response = self.llm.invoke(prompt)
        reflection = response.content

        print(f"Reflection:\n{reflection}\n")

        # Simple heuristic: if reflection mentions "adjust" or "change", replan
        needs_replan = any(
            word in reflection.lower()
            for word in ["adjust", "change", "replan", "different"]
        )

        if needs_replan:
            print("⚠️  Replanning needed!\n")
        else:
            print("✅ Progress is good, continuing...\n")

        return {"reflection": reflection, "replan_needed": needs_replan}

    def should_replan(self, state: PlannerState) -> str:
        """Decide whether to replan or continue"""
        if state.get("replan_needed", False):
            return "replan"
        return "continue"

    def finalize_result(self, state: PlannerState) -> PlannerState:
        """Finalize and present the result"""
        executed_steps = state.get("executed_steps", [])
        goal = state["goal"]

        print(f"{'=' * 80}")
        print("✅ FINALIZATION")
        print(f"{'=' * 80}\n")

        # Compile results
        results_summary = "\n".join(
            [f"• {s['step']}: {s['result']}" for s in executed_steps]
        )

        final_result = f"""Goal: {goal}

Completed Steps:
{results_summary}

Mission accomplished! ✓"""

        print(final_result)
        print()

        return {"final_result": final_result}

    def run(self, goal: str) -> str:
        """Run the planner agent on a goal"""
        initial_state = {
            "goal": goal,
            "plan": [],
            "current_step": 0,
            "executed_steps": [],
            "reflection": "",
            "replan_needed": False,
            "final_result": "",
        }

        final_state = self.workflow.invoke(initial_state)
        return final_state["final_result"]


def main():
    """Run the planner agent"""

    # Initialize LLM (using Gemini API)
    llm = get_gemini_llm(temperature=0.4, model="gemini-pro")

    # Create planner
    planner = PlannerAgent(llm)

    # Test goals
    goals = [
        "Find information about AI and calculate the sum of 100 + 200",
        "Search for weather information and format it nicely",
    ]

    print("\n" + "=" * 80)
    print("PLANNER-EXECUTOR-REFLECTOR AGENT DEMO")
    print("=" * 80)

    for goal in goals:
        print(f"\n\n{'#' * 80}")
        print(f"NEW GOAL: {goal}")
        print(f"{'#' * 80}\n")

        result = planner.run(goal)

        print(f"\n{'─' * 80}")
        print("GOAL COMPLETED!")
        print(f"{'─' * 80}\n")


if __name__ == "__main__":
    main()
