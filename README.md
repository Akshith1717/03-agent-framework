# Agent Framework (ReAct Pattern)

Tool-calling agent with planning, reasoning, and action loops.

## Architecture
```
User Query → Planner → [Reason → Act → Observe] loop → Final Answer
                    ↓
              Tool Registry
              (functions, APIs, RAG, etc.)
```

## Components
1. **Tool** - Function with name, description, schema, executor
2. **ToolRegistry** - Manages available tools
3. **Agent** - ReAct loop: Thought → Action → Observation
4. **Planner** - Optional: breaks complex tasks into steps
5. **Memory** - Conversation history + working memory
6. **Executor** - Runs tool calls safely