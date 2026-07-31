"""
Example usage of agent framework.
"""
from agent import Agent, create_agent
from planner import Planner, MultiAgent
from tools import Tool, ToolRegistry, ToolResult


# Custom tool example
def get_weather(city: str) -> str:
    """Get weather for a city (mock)."""
    return f"Weather in {city}: Sunny, 22°C"


def search_wikipedia(query: str) -> str:
    """Search Wikipedia (mock)."""
    return f"Wikipedia result for '{query}': [Summary would appear here]"


def main():
    # Create agent with custom tools
    registry = ToolRegistry()
    # Built-ins
    from tools import calculator, web_search, python_repl, get_current_time
    registry.register_function(calculator)
    registry.register_function(web_search)
    registry.register_function(python_repl)
    registry.register_function(get_current_time)
    # Custom
    registry.register(Tool.from_function(get_weather))
    registry.register(Tool.from_function(search_wikipedia))

    agent = Agent(registry=registry)

    # Test questions
    questions = [
        "What is 25 * 4 + 10?",
        "What time is it?",
        "Calculate the square root of 144",
        "Search for 'machine learning basics'",
    ]

    print("=" * 60)
    for q in questions:
        print(f"\nQ: {q}")
        result = agent.run(q)
        print(f"A: {result['answer']}")
        print(f"Steps: {len(result['steps'])}")
        for step in result['steps']:
            print(f"  [{step.type.value}] {step.content[:80]}")

    # Test planner
    print("\n" + "=" * 60)
    print("\nPlanner example:")
    planner = Planner(agent)
    plan = planner.plan("Research the history of Python programming language and summarize key milestones")
    print(f"Goal: {plan.goal}")
    print(f"Steps: {plan.steps}")


if __name__ == "__main__":
    main()