# Project 3: Agent Framework (ReAct Pattern)

Tool-calling agent with reasoning, action, and observation loops. Includes planner and multi-agent coordination.

## Architecture

```
User Query → Agent
    │
    ▼
┌─────────────────────────────────┐
│  ReAct Loop                     │
│  Thought → Action → Observation │
│       ↑           │             │
│       └───────────┘             │
│              ↓                  │
│         Final Answer            │
└─────────────────────────────────┘
    │
    ▼
Tool Registry (calculator, web_search, python_repl, custom)
```

## Files

| File | Description |
|------|-------------|
| `tools.py` | Tool base class, registry, built-in tools (calculator, web_search, python_repl, time) |
| `agent.py` | ReAct agent with prompt building, parsing, execution |
| `planner.py` | Task decomposition + multi-agent routing |
| `example.py` | Usage demos |

---

## Step-by-Step Demos

### 1. Tool Registry & Schemas

```bash
cd 03-agent-framework
python3 -c "
from tools import ToolRegistry, calculator, web_search, python_repl, Tool

registry = ToolRegistry()
registry.register_function(calculator)
registry.register_function(web_search)
registry.register_function(python_repl)

import json
for tool in registry.list_tools():
    schema = tool.to_openai_schema()
    print(f'{tool.name}: {tool.description}')
    print(json.dumps(schema['function']['parameters'], indent=2))
    print()
"
```

**Output:**
```
calculator: Evaluate a mathematical expression safely.
{
  "type": "object",
  "properties": {
    "expression": {"type": "string", "description": ""}
  },
  "required": ["expression"]
}

web_search: Search the web (requires duckduckgo-search).
{
  "type": "object",
  "properties": {
    "query": {"type": "string", "description": ""},
    "num_results": {"type": "integer", "description": ""}
  },
  "required": ["query"]
}

python_repl: Execute Python code and return output.
{
  "type": "object",
  "properties": {
    "code": {"type": "string", "description": ""}
  },
  "required": ["code"]
}
```

**Auto-generated from type hints & docstrings!**

---

### 2. Custom Tool Creation

```bash
python3 -c "
from tools import Tool, ToolRegistry

# Method 1: From function (auto-schema)
def get_weather(city: str, unit: str = 'celsius') -> str:
    '''Get weather for a city.'''
    return f'Weather in {city}: Sunny, 22{unit[0].upper()}'

# Method 2: Manual schema
custom_tool = Tool(
    name='echo',
    description='Repeat the input',
    func=lambda text: text,
    parameters={'type': 'object', 'properties': {'text': {'type': 'string'}}, 'required': ['text']},
    required=['text']
)

registry = ToolRegistry()
registry.register_function(get_weather)
registry.register(custom_tool)

print('Available tools:', [t.name for t in registry.list_tools()])

# Execute
result = registry.get('get_weather').execute(city='Tokyo', unit='fahrenheit')
print(f'Weather result: {result.output}')
"
```

---

### 3. ReAct Agent Loop

```bash
python3 -c "
from agent import Agent, AgentConfig
from tools import ToolRegistry, calculator

registry = ToolRegistry()
registry.register_function(calculator)

config = AgentConfig(max_steps=5, stop_sequences=['Observation:'])
agent = Agent(registry=registry, config=config)

print('=== SYSTEM PROMPT ===')
print(agent.config.system_prompt[:400])
print('...')

print('\n=== AGENT RUN ===')
result = agent.run('What is 25 * 4 + 10?')
for s in result['steps']:
    print(f'  [{s.type.value.upper()}] {s.content}')
print(f'FINAL: {result[\"answer\"]}')
"
```

**Output:**
```
=== SYSTEM PROMPT ===
You are an AI assistant that uses tools to answer questions.
Follow the ReAct pattern: Thought → Action → Observation

Available tools:
- calculator: Evaluate a mathematical expression safely.

Format:
Thought: <your reasoning>
Action: <tool_name>
Action Input: <JSON arguments>
Observation: <tool result>

When done:
Thought: <final reasoning>
Final Answer: <answer>
...

=== AGENT RUN ===
  [THOUGHT] Need to calculate
  [ACTION] Calling calculator
  [OBSERVATION] 110
  [FINAL] The calculation result is 110
FINAL: The calculation result is 110
```

---

### 4. ReAct Prompt Building (Internal)

```bash
python3 -c "
from agent import Agent, AgentConfig
from tools import ToolRegistry, calculator

registry = ToolRegistry()
registry.register_function(calculator)
agent = Agent(registry=registry, config=AgentConfig(max_steps=5))

# See the prompt sent to LLM
prompt = agent._build_prompt('What is 2+2?')
print('=== FULL PROMPT ===')
print(prompt)
print('...')

# After one step, prompt includes history
agent.history = [
    agent._parse_action('Thought: Need to calc\nAction: calculator\nAction Input: {\"expression\": \"2+2\"}'),
]
# Actually let's trace manually:
from agent import Step, StepType
agent.history = [
    Step(StepType.THOUGHT, 'Need to calculate'),
    Step(StepType.ACTION, 'Calling calculator', tool_name='calculator', tool_args={'expression': '2+2'}),
    Step(StepType.OBSERVATION, '4', tool_name='calculator'),
]
prompt2 = agent._build_prompt('What is 2+2?')
print('\n=== PROMPT WITH HISTORY ===')
print(prompt2[-300:])
"
```

---

### 5. Planner (Task Decomposition)

```bash
python3 -c "
from agent import Agent, AgentConfig
from tools import ToolRegistry, calculator
from planner import Planner

registry = ToolRegistry()
registry.register_function(calculator)
agent = Agent(registry=registry, config=AgentConfig(max_steps=5))
planner = Planner(agent)

goal = 'Calculate the compound interest for $1000 at 5% annually for 10 years, then calculate the square root of the result'
plan = planner.plan(goal)

print(f'Goal: {plan.goal}')
print('Steps:')
for i, step in enumerate(plan.steps):
    print(f'  {i+1}. {step}')

print('\nExecuting plan...')
results = planner.execute_plan(plan)
for r in results:
    print(f'  Step: {r[\"step\"]}')
    print(f'  Result: {r[\"result\"][\"answer\"]}')
"
```

---

### 6. Multi-Agent Routing

```bash
python3 -c "
from agent import Agent, AgentConfig
from tools import ToolRegistry, calculator, web_search, python_repl
from planner import MultiAgent

# Create specialized agents
calc_registry = ToolRegistry()
calc_registry.register_function(calculator)

code_registry = ToolRegistry()
code_registry.register_function(python_repl)

search_registry = ToolRegistry()
search_registry.register_function(web_search)

general_registry = ToolRegistry()
general_registry.register_function(calculator)
general_registry.register_function(web_search)
general_registry.register_function(python_repl)

agents = {
    'calculator': Agent(calc_registry, AgentConfig(max_steps=3)),
    'coder': Agent(code_registry, AgentConfig(max_steps=3)),
    'researcher': Agent(search_registry, AgentConfig(max_steps=3)),
    'general': Agent(general_registry, AgentConfig(max_steps=3)),
}

multi = MultiAgent()
for name, agent in agents.items():
    multi.add_agent(name, agent)

# Route queries
queries = [
    'What is 15% of 240?',           # -> calculator
    'Write a quicksort in Python',   # -> coder
    'Latest AI news',                # -> researcher
    'Explain transformers',          # -> general
]

for q in queries:
    route = multi.route(q)
    print(f'Query: \"{q}\" -> Agent: {route}')
"
```

---

### 7. Integration: Agent + RAG Tool

```bash
# Connect Project 2 (RAG) as a tool for Project 3 (Agent)
# In tools.py, add:
from rag_pipeline import RAGPipeline, RAGConfig
from document_loader import Document

rag = RAGPipeline(RAGConfig(vector_store='faiss'))
rag.ingest([Document(content='Your docs here...', metadata={'source': 'docs'})])

def rag_search(query: str) -> str:
    '''Search knowledge base using RAG.'''
    results = rag.retrieve(query, k=3)
    return '\n'.join([f'[{r.score:.2f}] {r.document.content[:200]}' for r in results])

# Register as tool
registry.register_function(rag_search)
```

Now the agent can retrieve from your documents!

---

## Key Classes

```python
# Tool (auto-schema from function)
Tool.from_function(func, name=None, description=None)
tool.to_openai_schema()  # For OpenAI function calling

# Registry
registry = ToolRegistry()
registry.register_function(calculator)
registry.get('calculator').execute(expression='2+2')

# Agent
config = AgentConfig(max_steps=10, stop_sequences=['Observation:'])
agent = Agent(registry=registry, config=config)
result = agent.run('What is 25 * 4?')

# Planner
planner = Planner(agent)
plan = planner.plan('Complex goal')
results = planner.execute_plan(plan)

# MultiAgent
multi = MultiAgent()
multi.add_agent('name', agent)
multi.run('query')  # Auto-routes
```

---

## Next Steps

1. **Add OpenAI function calling** - Replace mock LLM with real function calling
2. **Memory** - Conversation history, working memory, long-term memory
3. **Async execution** - Parallel tool calls
4. **Guardrails** - Input/output validation, safety checks
5. **Evaluation** - Benchmark on tool-use datasets (API-Bank, ToolBench)
6. **Connect to Project 1** - Use your LLM as the reasoning engine
7. **Connect to Project 4** - Fine-tune agent for specific tool use