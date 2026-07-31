"""
Agent implementation with ReAct pattern.
"""
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum
import json

from tools import Tool, ToolRegistry, ToolResult, create_default_registry


class StepType(Enum):
    THOUGHT = "thought"
    ACTION = "action"
    OBSERVATION = "observation"
    FINAL = "final"


@dataclass
class Step:
    """Single step in agent trajectory."""
    type: StepType
    content: str
    tool_name: str = None
    tool_args: Dict = None
    tool_result: ToolResult = None


@dataclass
class AgentConfig:
    max_steps: int = 10
    system_prompt: str = None
    stop_sequences: List[str] = field(default_factory=lambda: ["Observation:"])


class Agent:
    """ReAct agent with tool calling."""

    def __init__(
        self,
        registry: ToolRegistry = None,
        config: AgentConfig = None,
        llm_client: Any = None,
        model: str = "gpt-4",
    ):
        self.registry = registry or create_default_registry()
        self.config = config or AgentConfig()
        self.llm_client = llm_client
        self.model = model
        self.history: List[Step] = []

        if self.config.system_prompt is None:
            self.config.system_prompt = self._default_system_prompt()

    def _default_system_prompt(self) -> str:
        tools_desc = "\n".join([
            f"- {t.name}: {t.description}" for t in self.registry.list_tools()
        ])
        return f"""You are an AI assistant that uses tools to answer questions.
Follow the ReAct pattern: Thought → Action → Observation

Available tools:
{tools_desc}

Format:
Thought: <your reasoning>
Action: <tool_name>
Action Input: <JSON arguments>
Observation: <tool result>

When done:
Thought: <final reasoning>
Final Answer: <answer>"""

    def _build_prompt(self, question: str) -> str:
        """Build prompt with history."""
        prompt = self.config.system_prompt + "\n\nQuestion: " + question + "\n\n"

        for step in self.history:
            if step.type == StepType.THOUGHT:
                prompt += f"Thought: {step.content}\n"
            elif step.type == StepType.ACTION:
                prompt += f"Action: {step.tool_name}\n"
                prompt += f"Action Input: {json.dumps(step.tool_args)}\n"
            elif step.type == StepType.OBSERVATION:
                prompt += f"Observation: {step.tool_result}\n"
            elif step.type == StepType.FINAL:
                prompt += f"Final Answer: {step.content}\n"

        return prompt

    def _call_llm(self, prompt: str) -> str:
        """Call LLM API."""
        if self.llm_client is None:
            # Mock for testing
            return self._mock_llm(prompt)

        try:
            from openai import OpenAI
            client = self.llm_client or OpenAI()
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                stop=self.config.stop_sequences,
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error calling LLM: {e}"

    def _mock_llm(self, prompt: str) -> str:
        """Mock LLM for testing without API key."""
        # Simple heuristic: if question has numbers, use calculator
        if "calculate" in prompt.lower() or any(c.isdigit() for c in prompt):
            return 'Thought: Need to calculate\nAction: calculator\nAction Input: {"expression": "2+2"}'
        if "time" in prompt.lower():
            return 'Thought: Need current time\nAction: get_current_time\nAction Input: {}'
        if "search" in prompt.lower():
            return 'Thought: Need to search\nAction: web_search\nAction Input: {"query": "test"}'
        return "Thought: I have enough info\nFinal Answer: Mock answer"

    def _parse_action(self, text: str) -> Optional[Dict]:
        """Parse action from LLM output."""
        try:
            lines = text.strip().split("\n")
            action_line = next((l for l in lines if l.startswith("Action:")), None)
            input_line = next((l for l in lines if l.startswith("Action Input:")), None)

            if action_line and input_line:
                tool_name = action_line.replace("Action:", "").strip()
                tool_args = json.loads(input_line.replace("Action Input:", "").strip())
                return {"tool_name": tool_name, "tool_args": tool_args}
        except Exception:
            pass
        return None

    def _parse_final(self, text: str) -> Optional[str]:
        """Parse final answer from LLM output."""
        for line in text.strip().split("\n"):
            if line.startswith("Final Answer:"):
                return line.replace("Final Answer:", "").strip()
        return None

    def run(self, question: str) -> Dict[str, Any]:
        """Run agent on question."""
        self.history = []

        for step_num in range(self.config.max_steps):
            prompt = self._build_prompt(question)
            response = self._call_llm(prompt)

            # Check for final answer
            final = self._parse_final(response)
            if final:
                self.history.append(Step(StepType.FINAL, final))
                return {
                    "answer": final,
                    "steps": self.history,
                    "success": True,
                }

            # Parse thought
            thought_lines = [l for l in response.split("\n") if l.startswith("Thought:")]
            if thought_lines:
                self.history.append(Step(StepType.THOUGHT, thought_lines[-1].replace("Thought:", "").strip()))

            # Parse and execute action
            action = self._parse_action(response)
            if action:
                tool = self.registry.get(action["tool_name"])
                if tool:
                    self.history.append(Step(
                        StepType.ACTION,
                        f"Calling {action['tool_name']}",
                        tool_name=action["tool_name"],
                        tool_args=action["tool_args"],
                    ))
                    result = tool.execute(**action["tool_args"])
                    self.history.append(Step(
                        StepType.OBSERVATION,
                        str(result),
                        tool_name=action["tool_name"],
                        tool_result=result,
                    ))
                else:
                    self.history.append(Step(
                        StepType.OBSERVATION,
                        f"Error: Unknown tool {action['tool_name']}",
                    ))
            else:
                # No action parsed, treat as thought
                self.history.append(Step(StepType.THOUGHT, response))

        return {
            "answer": "Max steps reached",
            "steps": self.history,
            "success": False,
        }


def create_agent(llm_client=None, model="gpt-4", extra_tools=None) -> Agent:
    """Factory to create agent with optional extra tools."""
    registry = create_default_registry()
    if extra_tools:
        for tool in extra_tools:
            registry.register(tool)
    return Agent(registry=registry, llm_client=llm_client, model=model)