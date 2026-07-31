"""
Core agent framework: Tools, Registry, Memory.
"""
import json
import inspect
from typing import Any, Callable, Dict, List, Optional, get_type_hints
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from enum import Enum


class ToolResult:
    """Result of tool execution."""
    def __init__(self, success: bool, output: Any = None, error: str = None):
        self.success = success
        self.output = output
        self.error = error

    def __str__(self):
        if self.success:
            return str(self.output)
        return f"Error: {self.error}"


@dataclass
class Tool:
    """Tool definition with schema."""
    name: str
    description: str
    func: Callable
    parameters: Dict[str, Any] = field(default_factory=dict)
    required: List[str] = field(default_factory=list)

    @classmethod
    def from_function(cls, func: Callable, name: str = None, description: str = None):
        """Create tool from function using type hints and docstring."""
        sig = inspect.signature(func)
        type_hints = get_type_hints(func)
        doc = inspect.getdoc(func) or ""

        # Parse parameters
        properties = {}
        required = []
        for param_name, param in sig.parameters.items():
            if param_name in ("self", "cls"):
                continue
            param_type = type_hints.get(param_name, str)
            properties[param_name] = {
                "type": _python_type_to_json(param_type),
                "description": "",
            }
            if param.default == inspect.Parameter.empty:
                required.append(param_name)

        return cls(
            name=name or func.__name__,
            description=description or doc.split("\n")[0],
            func=func,
            parameters={"type": "object", "properties": properties, "required": required},
            required=required,
        )

    def to_openai_schema(self) -> Dict:
        """Convert to OpenAI function calling schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def execute(self, **kwargs) -> ToolResult:
        """Execute the tool."""
        try:
            result = self.func(**kwargs)
            return ToolResult(success=True, output=result)
        except Exception as e:
            return ToolResult(success=False, error=str(e))


def _python_type_to_json(py_type) -> str:
    """Map Python type to JSON schema type."""
    if py_type == str:
        return "string"
    elif py_type == int:
        return "integer"
    elif py_type == float:
        return "number"
    elif py_type == bool:
        return "boolean"
    elif py_type == list or getattr(py_type, "__origin__", None) == list:
        return "array"
    elif py_type == dict or getattr(py_type, "__origin__", None) == dict:
        return "object"
    return "string"


class ToolRegistry:
    """Registry of available tools."""

    def __init__(self):
        self.tools: Dict[str, Tool] = {}

    def register(self, tool: Tool):
        self.tools[tool.name] = tool

    def register_function(self, func: Callable, name: str = None, description: str = None):
        tool = Tool.from_function(func, name, description)
        self.register(tool)
        return tool

    def get(self, name: str) -> Optional[Tool]:
        return self.tools.get(name)

    def list_tools(self) -> List[Tool]:
        return list(self.tools.values())

    def get_schemas(self) -> List[Dict]:
        return [t.to_openai_schema() for t in self.tools.values()]


# Built-in tools
def calculator(expression: str) -> float:
    """Evaluate a mathematical expression safely."""
    import ast
    import operator

    ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
    }

    def eval_node(node):
        if isinstance(node, ast.Constant):
            return node.value
        elif isinstance(node, ast.BinOp):
            return ops[type(node.op)](eval_node(node.left), eval_node(node.right))
        elif isinstance(node, ast.UnaryOp):
            return ops[type(node.op)](eval_node(node.operand))
        raise ValueError("Unsupported expression")

    tree = ast.parse(expression, mode="eval")
    return eval_node(tree.body)


def web_search(query: str, num_results: int = 5) -> List[Dict]:
    """Search the web (requires duckduckgo-search)."""
    try:
        from duckduckgo_search import DDGS
    except ImportError:
        return [{"error": "duckduckgo-search not installed"}]

    results = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=num_results):
            results.append({
                "title": r.get("title"),
                "href": r.get("href"),
                "body": r.get("body"),
            })
    return results


def python_repl(code: str) -> str:
    """Execute Python code and return output."""
    import sys
    from io import StringIO

    old_stdout = sys.stdout
    sys.stdout = StringIO()
    try:
        exec(code, {})
        output = sys.stdout.getvalue()
    except Exception as e:
        output = f"Error: {e}"
    finally:
        sys.stdout = old_stdout
    return output


def get_current_time() -> str:
    """Get current date and time."""
    from datetime import datetime
    return datetime.now().isoformat()


# Default registry with built-in tools
def create_default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_function(calculator, "calculator", "Evaluate mathematical expressions")
    registry.register_function(web_search, "web_search", "Search the web for information")
    registry.register_function(python_repl, "python_repl", "Execute Python code")
    registry.register_function(get_current_time, "get_current_time", "Get current date/time")
    return registry