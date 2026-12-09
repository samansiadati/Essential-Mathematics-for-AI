"""Chapter 2, Lab 2: Order of operations and operator precedence.

Run:  python lab2_order_of_operations.py
"""
import ast

_OPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/",
        ast.FloorDiv: "//", ast.Mod: "%", ast.Pow: "**"}


def parenthesize(expr):
    """Return `expr` with every operation wrapped in parentheses, showing
    exactly how Python groups it."""
    def walk(node):
        if isinstance(node, ast.BinOp):
            return f"({walk(node.left)} {_OPS[type(node.op)]} " \
                   f"{walk(node.right)})"
        if isinstance(node, ast.UnaryOp):
            sign = "-" if isinstance(node.op, ast.USub) else "+"
            return f"({sign}{walk(node.operand)})"
        if isinstance(node, ast.Constant):
            return repr(node.value)
        raise ValueError(f"unsupported syntax: {type(node).__name__}")
    return walk(ast.parse(expr, mode="eval").body)


def show(expr):
    print(f"{expr:<26} -> {parenthesize(expr):<38} = {eval(expr)}")


def main():
    print("=== How Python groups expressions ===")
    for expr in ("3 + 4 * 2 - 6 / 3",
                 "2 + 3 * (4 - 1) ** 2 / 9",
                 "24 / 4 * 2",
                 "10 - 4 + 3",
                 "2 ** 3 ** 2",
                 "-3 ** 2",
                 "(-3) ** 2",
                 "7 // 2 * 2"):
        show(expr)

    print("\n=== Ambiguity and parentheses ===")
    print("8 / 2 * (2 + 2)   =", 8 / 2 * (2 + 2))
    print("8 / (2 * (2 + 2)) =", 8 / (2 * (2 + 2)))
    print("3 + 5 / 2 + 2     =", 3 + 5 / 2 + 2)
    print("(3 + 5) / (2 + 2) =", (3 + 5) / (2 + 2))
    print("sqrt(9+16) vs sqrt(9)+sqrt(16):",
          (9 + 16) ** 0.5, 9 ** 0.5 + 16 ** 0.5)


if __name__ == "__main__":
    main()
