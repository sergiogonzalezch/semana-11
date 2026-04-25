import ast
import operator

ALLOWED_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.USub: operator.neg,
}


def calculate(expression: str) -> str:
    try:
        tree = ast.parse(expression, mode="eval")

        def eval_node(node):
            if isinstance(node, ast.Expression):
                return eval_node(node.body)
            elif isinstance(node, ast.Constant):
                return node.value
            elif isinstance(node, ast.BinOp):
                op = ALLOWED_OPS.get(type(node.op))
                if not op:
                    raise ValueError(f"Operación no permitida")
                return op(eval_node(node.left), eval_node(node.right))
            elif isinstance(node, ast.UnaryOp):
                op = ALLOWED_OPS.get(type(node.op))
                if not op:
                    raise ValueError(f"Operación no permitida")
                return op(eval_node(node.operand))
            else:
                raise ValueError(f"Expresión no permitida")

        return str(round(float(eval_node(tree)), 2))
    except Exception as e:
        return f"Error: {str(e)}"


CALCULATOR_SCHEMA = {
    "type": "function",
    "function": {
        "name": "calculate",
        "description": "Calcula expresiones matemáticas con precisión. SIEMPRE usa esta herramienta para cálculos.",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "Expresión. Ej: '72 * 3 * 0.9'"}
            },
            "required": ["expression"]
        }
    }
}