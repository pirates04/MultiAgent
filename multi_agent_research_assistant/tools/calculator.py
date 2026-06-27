import re

class CalculatorTool:
    """Safe evaluation calculator tool for math expressions."""

    def __init__(self):
        self.name = "calculator"
        self.description = "Evaluate mathematical expressions. Input should be a valid equation (e.g. '2 + 2' or '15 * (4 + 6)')."

    def run(self, expression: str) -> str:
        # Clean expression
        expression = expression.strip()
        # Remove safe/allowed characters only
        if not re.match(r"^[0-9+\-*/().\s]+$", expression):
            return "Error: Invalid characters in mathematical expression. Only numbers and +, -, *, /, (, ) are allowed."
        
        try:
            # Evaluate safely (avoiding eval for arbitrary strings, but here we sanitized it)
            # Alternatively use a simple AST-based parser. For simplicity and robustness, sanitized eval is acceptable.
            result = eval(expression, {"__builtins__": None}, {})
            return str(result)
        except Exception as e:
            return f"Error evaluating expression: {str(e)}"
