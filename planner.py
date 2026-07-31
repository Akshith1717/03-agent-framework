"""
Planner for complex tasks - breaks down into subtasks.
"""
from typing import List, Dict, Any
from dataclasses import dataclass
from agent import Agent, AgentConfig


@dataclass
class Plan:
    """Execution plan with steps."""
    goal: str
    steps: List[str]
    current_step: int = 0


class Planner:
    """Decompose complex goals into executable steps."""

    def __init__(self, agent: Agent):
        self.agent = agent

    def plan(self, goal: str) -> Plan:
        """Create plan for goal."""
        prompt = f"""Break down this goal into 3-5 concrete steps that can be executed with tools.
Goal: {goal}

Steps (one per line, no numbering needed):"""

        # Use agent's LLM to plan
        response = self.agent._call_llm(prompt)
        steps = [s.strip() for s in response.strip().split("\n") if s.strip()]
        return Plan(goal=goal, steps=steps)

    def execute_plan(self, plan: Plan) -> List[Dict]:
        """Execute each step in plan."""
        results = []
        for i, step in enumerate(plan.steps):
            plan.current_step = i
            result = self.agent.run(step)
            results.append({
                "step": step,
                "result": result,
            })
            # Could add logic to stop on failure
        return results


class MultiAgent:
    """Coordinate multiple specialized agents."""

    def __init__(self):
        self.agents: Dict[str, Agent] = {}

    def add_agent(self, name: str, agent: Agent):
        self.agents[name] = agent

    def route(self, question: str) -> str:
        """Route to best agent based on question."""
        # Simple keyword routing
        if any(k in question.lower() for k in ["calculate", "math", "compute"]):
            return "calculator"
        if any(k in question.lower() for k in ["search", "find", "look up"]):
            return "researcher"
        if any(k in question.lower() for k in ["code", "python", "program"]):
            return "coder"
        return "general"

    def run(self, question: str) -> Dict:
        agent_name = self.route(question)
        agent = self.agents.get(agent_name, self.agents.get("general"))
        if agent:
            return agent.run(question)
        return {"answer": "No suitable agent", "success": False}