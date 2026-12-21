"""Validate and calculate formula expressions."""

import ast
import keyword
import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

FORMULA_ALLOWED_FUNCTIONS = {
    "sqrt": np.sqrt,
    "log": np.log,
    "ln": np.log,
    "log10": np.log10,
    "log2": np.log2,
    "exp": np.exp,
    "abs": np.abs,
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "minimum": np.minimum,
    "maximum": np.maximum,
    "min": np.minimum,
    "max": np.maximum,
    "clip": np.clip,
}


FORMULA_FUNCTION_ARITY = {
    "sqrt": 1,
    "log": 1,
    "ln": 1,
    "log10": 1,
    "log2": 1,
    "exp": 1,
    "abs": 1,
    "sin": 1,
    "cos": 1,
    "tan": 1,
    "minimum": 2,
    "maximum": 2,
    "min": 2,
    "max": 2,
    "clip": 3,
}


FORMULA_ALLOWED_CONSTANTS = {
    "pi": float(np.pi),
    "e": float(np.e),
    "nan": float("nan"),
}


def format_formula_allowed_functions() -> str:
    """List the permitted function names for formula help."""
    return ", ".join(f"{name}()" for name in sorted(FORMULA_ALLOWED_FUNCTIONS))


FORMULA_BARE_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


FORMULA_INTERNAL_VARIABLE_PREFIX = "__elementti_formula_var_"


FORMULA_MAX_EXPRESSION_LENGTH = 500


@dataclass
class CompiledFormula:
    """Keep the validated expression tree and its mapping back to input names."""

    original_expression: str
    prepared_expression: str
    tree: ast.Expression
    token_to_name: Dict[str, str]
    referenced_names: List[str]


def is_formula_bare_name_allowed(name: str) -> bool:
    """Return True if an input map can safely be used without [brackets]."""
    if not FORMULA_BARE_NAME_RE.fullmatch(name):
        return False
    if keyword.iskeyword(name):
        return False
    if name in FORMULA_ALLOWED_FUNCTIONS or name in FORMULA_ALLOWED_CONSTANTS:
        return False
    return True


def build_formula_name_tokens(available_names: List[str]) -> Dict[str, str]:
    """Assign an internal expression token to each input in order."""
    return {
        name: f"{FORMULA_INTERNAL_VARIABLE_PREFIX}{index}"
        for index, name in enumerate(available_names)
    }


def prepare_formula_expression(
    expression: str, available_names: List[str]
) -> Tuple[str, Dict[str, str]]:
    """Replace named map references and return the expression and token lookup."""
    text = unicodedata.normalize("NFKC", str(expression)).strip()
    if text == "":
        raise ValueError("Formula expression is empty.")
    if len(text) > FORMULA_MAX_EXPRESSION_LENGTH:
        raise ValueError(
            f"Formula expression is too long. Keep it under {FORMULA_MAX_EXPRESSION_LENGTH} characters."
        )

    name_to_token = build_formula_name_tokens(available_names)

    def replace_named_reference(match: re.Match) -> str:
        # Users may write either [Exact map name] or {{Exact map name}}.
        # Square brackets are shown in the UI; braces are accepted as a readable alias.
        map_name = (match.group(1) if match.group(1) is not None else match.group(2)).strip()
        if map_name not in name_to_token:
            available = ", ".join(available_names) if available_names else "none"
            raise ValueError(
                f"Formula uses unknown map name '{map_name}'. Available input maps: {available}."
            )
        return name_to_token[map_name]

    prepared = re.sub(r"\[([^\[\]]+)\]|\{([^{}]+)\}", replace_named_reference, text)
    if "[" in prepared or "]" in prepared:
        raise ValueError(
            "Formula has unmatched square brackets. Use [Exact map name] for names with spaces or symbols."
        )
    if "{" in prepared or "}" in prepared:
        raise ValueError(
            "Formula has unmatched braces. Use {Exact map name} for names with spaces or symbols."
        )

    # Replace bare input names with internal tokens. Sort by length to avoid
    # replacing a shorter name inside a longer one, e.g. Fe inside Fe_total.
    for name in sorted(available_names, key=len, reverse=True):
        if not is_formula_bare_name_allowed(name):
            continue
        token = name_to_token[name]
        pattern = r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])"
        prepared = re.sub(pattern, token, prepared)

    token_to_name = {token: name for name, token in name_to_token.items()}
    return prepared, token_to_name


class FormulaAstValidator(ast.NodeVisitor):
    """Reject syntax outside the supported numerical expression language."""

    def __init__(self, token_to_name: Dict[str, str]):
        self.token_to_name = token_to_name
        self.referenced_tokens = set()

    def visit_Expression(self, node: ast.Expression) -> None:
        """Check the body of the expression."""
        self.visit(node.body)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        """Check both operands and the arithmetic operator."""
        if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            if isinstance(node.op, ast.BitXor):
                raise ValueError("Formula uses '^'. Use '**' for powers, for example X**2.")
            raise ValueError("Formula supports only +, -, *, /, and ** operators.")
        self.visit(node.left)
        self.visit(node.right)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        """Check the sign operator and its operand."""
        if not isinstance(node.op, (ast.UAdd, ast.USub)):
            raise ValueError("Formula supports only unary + and unary -.")
        self.visit(node.operand)

    def visit_Constant(self, node: ast.Constant) -> None:
        """Check the type of the literal."""
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("Formula constants must be numbers.")

    def visit_Name(self, node: ast.Name) -> None:
        """Resolve a permitted constant or record a referenced map."""
        if node.id in self.token_to_name:
            self.referenced_tokens.add(node.id)
            return
        if node.id in FORMULA_ALLOWED_CONSTANTS:
            return
        if node.id in FORMULA_ALLOWED_FUNCTIONS:
            raise ValueError(f"Formula function '{node.id}' must be called with parentheses.")
        raise ValueError(
            f"Formula uses unknown name '{node.id}'. Use input-map names, [Exact map name] or {{Exact map name}}, "
            f"numbers, or approved functions: {format_formula_allowed_functions()}."
        )

    def visit_Call(self, node: ast.Call) -> None:
        """Check the function name, argument count and argument expressions."""
        if not isinstance(node.func, ast.Name) or node.func.id not in FORMULA_ALLOWED_FUNCTIONS:
            raise ValueError(
                f"Formula functions are limited to the approved functions: {format_formula_allowed_functions()}."
            )
        if node.keywords:
            raise ValueError("Formula functions do not accept keyword arguments.")
        expected = FORMULA_FUNCTION_ARITY[node.func.id]
        if len(node.args) != expected:
            raise ValueError(f"Formula function '{node.func.id}' expects {expected} argument(s).")
        for arg in node.args:
            self.visit(arg)

    def generic_visit(self, node: ast.AST) -> None:
        """Reject unsupported syntax during validation."""
        raise ValueError(f"Formula contains unsupported syntax: {type(node).__name__}.")


def compile_formula_expression(expression: str, available_names: List[str]) -> CompiledFormula:
    """Parse a formula and collect its input references without evaluating it."""
    prepared, token_to_name = prepare_formula_expression(expression, available_names)
    try:
        tree = ast.parse(prepared, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Formula syntax is invalid: {exc.msg}.")

    validator = FormulaAstValidator(token_to_name)
    validator.visit(tree)

    name_to_token = build_formula_name_tokens(available_names)
    referenced_names = [
        name for name in available_names if name_to_token[name] in validator.referenced_tokens
    ]
    if not referenced_names:
        raise ValueError("Formula must reference at least one input map.")

    return CompiledFormula(
        original_expression=str(expression).strip(),
        prepared_expression=prepared,
        tree=tree,
        token_to_name=token_to_name,
        referenced_names=referenced_names,
    )


class FormulaEvaluator(ast.NodeVisitor):
    """Calculate values by visiting a validated expression tree."""

    def __init__(self, compiled: CompiledFormula, arrays_by_name: Dict[str, np.ndarray]):
        self.compiled = compiled
        self.arrays_by_name = arrays_by_name

    def visit_Expression(self, node: ast.Expression):
        """Evaluate the body of the expression."""
        return self.visit(node.body)

    def visit_BinOp(self, node: ast.BinOp):
        """Apply the selected binary operation to its two operands."""
        left = self.visit(node.left)
        right = self.visit(node.right)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Pow):
                return left**right
        raise ValueError("Formula supports only +, -, *, /, and ** operators.")

    def visit_UnaryOp(self, node: ast.UnaryOp):
        """Apply a unary sign to the calculated operand."""
        value = self.visit(node.operand)
        if isinstance(node.op, ast.UAdd):
            return value
        if isinstance(node.op, ast.USub):
            return -value
        raise ValueError("Formula supports only unary + and unary -.")

    def visit_Constant(self, node: ast.Constant):
        """Return the numerical literal."""
        return float(node.value)

    def visit_Name(self, node: ast.Name):
        """Look up an input array or a named constant."""
        if node.id in self.compiled.token_to_name:
            map_name = self.compiled.token_to_name[node.id]
            if map_name not in self.arrays_by_name:
                raise ValueError(f"Formula input map '{map_name}' was not loaded.")
            return self.arrays_by_name[map_name]
        if node.id in FORMULA_ALLOWED_CONSTANTS:
            return FORMULA_ALLOWED_CONSTANTS[node.id]
        raise ValueError(f"Formula uses unknown name '{node.id}'.")

    def visit_Call(self, node: ast.Call):
        """Apply a permitted function to the evaluated arguments."""
        function_name = node.func.id
        function = FORMULA_ALLOWED_FUNCTIONS[function_name]
        args = [self.visit(arg) for arg in node.args]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
            return function(*args)

    def generic_visit(self, node: ast.AST):
        """Reject an unexpected node during evaluation."""
        raise ValueError(f"Formula contains unsupported syntax: {type(node).__name__}.")


def evaluate_compiled_formula(
    compiled: CompiledFormula,
    arrays_by_name: Dict[str, np.ndarray],
    formula_name: str,
) -> np.ndarray:
    """Evaluate the compiled expression and return a map with invalid results marked as NaN."""
    missing = [name for name in compiled.referenced_names if name not in arrays_by_name]
    if missing:
        raise ValueError(
            f"Formula '{formula_name}' uses input map(s) that were not loaded: {', '.join(missing)}."
        )

    shapes = {arrays_by_name[name].shape for name in compiled.referenced_names}
    if len(shapes) != 1:
        details = ", ".join(
            f"{name}: {arrays_by_name[name].shape}" for name in compiled.referenced_names
        )
        raise ValueError(
            f"Formula '{formula_name}' cannot be calculated because referenced maps have different shapes: {details}."
        )
    target_shape = next(iter(shapes))

    evaluator = FormulaEvaluator(compiled, arrays_by_name)
    result = evaluator.visit(compiled.tree)

    if np.isscalar(result):
        result_array = np.full(target_shape, float(result), dtype=float)
    else:
        result_array = np.asarray(result, dtype=float)
        if result_array.shape == ():
            result_array = np.full(target_shape, float(result_array), dtype=float)
        elif result_array.shape != target_shape:
            raise ValueError(
                f"Formula '{formula_name}' produced shape {result_array.shape}, expected {target_shape}."
            )
        else:
            result_array = np.array(result_array, dtype=float, copy=True)

    result_array[~np.isfinite(result_array)] = np.nan
    return result_array
