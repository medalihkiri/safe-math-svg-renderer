"""Hybrid Graph, French Variation Table, Euclidean Geometry & Probability Tree Renderer.

Provides safe, deterministic visual rendering for math, geometry, and probability exercises:
1. `FunctionPlotSpec` -> Matplotlib (`Agg`) -> publication-grade SVG / PNG using a
   strict `ast` + `numpy` expression evaluator (**never** `eval()`).
2. `VariationTableSpec` -> deterministic SVG French *tableau de variations* with sign
   rows (`+`/`-`/`0`), double vertical bars (`||`) for forbidden values, and arrows.
3. `GeometrySvgSpec` -> deterministic 2D Euclidean / complex-plane SVG renderer
   (axes, circles, lines, segments, vectors, polygons, right-angle squares, angle arcs, tick marks).
4. `ProbabilityTreeSpec` -> deterministic French *arbre pondéré* SVG renderer.
"""

from __future__ import annotations

import ast
import html
import io
import math
from pathlib import Path
from typing import Callable, Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


# ===========================================================================
# 1. SAFE AST + NUMPY MATHEMATICAL EVALUATOR (ZERO eval() USAGE)
# ===========================================================================

_ALLOWED_NUMPY_FUNCS: dict[str, Callable[..., np.ndarray]] = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "arcsin": np.arcsin,
    "arccos": np.arccos,
    "arctan": np.arctan,
    "asin": np.arcsin,
    "acos": np.arccos,
    "atan": np.arctan,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "tanh": np.tanh,
    "exp": np.exp,
    "ln": np.log,
    "log": np.log,
    "log10": np.log10,
    "sqrt": np.sqrt,
    "cbrt": np.cbrt,
    "abs": np.abs,
    "floor": np.floor,
    "ceil": np.ceil,
    "sign": np.sign,
    "maximum": np.maximum,
    "minimum": np.minimum,
}

_ALLOWED_CONSTANTS: dict[str, float] = {
    "e": float(math.e),
    "pi": float(math.pi),
}

_MAX_AST_NODES = 120
_MAX_EXPONENT_ABS = 64.0


class UnsafeMathExpressionError(ValueError):
    """Raised when an expression contains disallowed AST constructs or unknown identifiers."""


def _validate_ast_tree(tree: ast.AST) -> None:
    """Reject any AST node outside a strict mathematical whitelist."""
    nodes = list(ast.walk(tree))
    if len(nodes) > _MAX_AST_NODES:
        raise UnsafeMathExpressionError(
            f"Expression exceeds maximum AST complexity ({len(nodes)} > {_MAX_AST_NODES})."
        )

    allowed_node_types = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Call,
        ast.Name,
        ast.Load,
        ast.Constant,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.Pow,
        ast.Mod,
        ast.UAdd,
        ast.USub,
    )
    for node in nodes:
        if not isinstance(node, allowed_node_types):
            raise UnsafeMathExpressionError(
                f"Disallowed AST construct '{type(node).__name__}' in math expression."
            )
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise UnsafeMathExpressionError(
                    f"Only numeric constants are permitted, got {type(node.value).__name__}."
                )
        elif isinstance(node, ast.Name):
            if (
                node.id != "x"
                and node.id not in _ALLOWED_CONSTANTS
                and node.id not in _ALLOWED_NUMPY_FUNCS
            ):
                raise UnsafeMathExpressionError(f"Unknown identifier '{node.id}' in expression.")
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_NUMPY_FUNCS:
                func_desc = getattr(node.func, "id", type(node.func).__name__)
                raise UnsafeMathExpressionError(f"Disallowed function call '{func_desc}'.")
            if node.keywords:
                raise UnsafeMathExpressionError("Keyword arguments are not permitted in math calls.")


def _eval_ast_node(node: ast.AST, x_arr: np.ndarray) -> np.ndarray:
    """Recursively evaluate a validated AST node over a NumPy float64 array."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, x_arr)

    if isinstance(node, ast.Constant):
        return np.full_like(x_arr, float(node.value), dtype=np.float64)

    if isinstance(node, ast.Name):
        if node.id == "x":
            return x_arr.astype(np.float64, copy=False)
        return np.full_like(x_arr, _ALLOWED_CONSTANTS[node.id], dtype=np.float64)

    if isinstance(node, ast.UnaryOp):
        operand = _eval_ast_node(node.operand, x_arr)
        if isinstance(node.op, ast.UAdd):
            return operand
        if isinstance(node.op, ast.USub):
            return -operand

    if isinstance(node, ast.BinOp):
        left = _eval_ast_node(node.left, x_arr)
        right = _eval_ast_node(node.right, x_arr)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return np.divide(left, right)
        if isinstance(node.op, ast.Mod):
            return np.mod(left, right)
        if isinstance(node.op, ast.Pow):
            if np.any(np.abs(right[np.isfinite(right)]) > _MAX_EXPONENT_ABS):
                raise UnsafeMathExpressionError(
                    f"Exponent magnitude exceeds safe limit ({_MAX_EXPONENT_ABS})."
                )
            return np.power(left, right)

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _ALLOWED_NUMPY_FUNCS[node.func.id]
        args = [_eval_ast_node(arg, x_arr) for arg in node.args]
        return np.asarray(fn(*args), dtype=np.float64)

    raise UnsafeMathExpressionError(f"Unsupported AST node: {type(node).__name__}")


def evaluate_math_expr_safe(expression: str, x_values: np.ndarray | float) -> np.ndarray:
    """Safely parse and evaluate a mathematical expression in `x` without `eval()`."""
    cleaned = expression.strip().replace("^", "**")
    if not cleaned:
        raise UnsafeMathExpressionError("Empty mathematical expression.")
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise UnsafeMathExpressionError(f"Invalid math syntax in '{expression}': {exc}") from exc

    _validate_ast_tree(tree)
    x_arr = np.atleast_1d(np.asarray(x_values, dtype=np.float64))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = _eval_ast_node(tree, x_arr)
    return np.asarray(result, dtype=np.float64)


# ===========================================================================
# 2. PYDANTIC SPECS & MATPLOTLIB FUNCTION / INTEGRAL RENDERER
# ===========================================================================


class FunctionCurveSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expression: str = Field(
        min_length=1,
        description="Safe math expression in 'x', e.g. 'ln(x)/(1 - ln(x))' or 'x*exp(x)/(1 + x)'.",
    )
    label: str = Field(default="C_f", description="Legend / curve label.")
    domain_min: float | None = None
    domain_max: float | None = None
    color: str = "#1d4ed8"
    linestyle: Literal["solid", "dashed", "dotted"] = "solid"
    linewidth: float = Field(default=2.2, ge=0.5, le=6.0)


class AsymptoteSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["vertical", "horizontal", "oblique"]
    value_or_expr: str = Field(
        description="Constant value (e.g. 'e' or '0') for vertical/horizontal, or 'x' expression for oblique."
    )
    label: str = ""
    color: str = "#dc2626"


class TangentSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x0: float
    func_expression: str = Field(description="Expression of f(x) used to compute tangent at x0.")
    half_length: float = Field(default=1.5, ge=0.1, le=20.0)
    label: str = "T"
    color: str = "#059669"


class LabeledPoint2D(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x: float
    y: float
    label: str
    dx: float = 0.12
    dy: float = 0.15
    color: str = "#0f172a"


class ShadedIntegralSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expr_top: str
    expr_bottom: str = "0"
    a: float
    b: float
    label: str = "Aire"
    color: str = "#93c5fd"
    alpha: float = Field(default=0.35, ge=0.05, le=0.9)


class FunctionPlotSpec(BaseModel):
    """Complete safe specification for rendering Baccalaureate analysis plots."""

    model_config = ConfigDict(extra="forbid")

    title: str = ""
    x_min: float = -4.0
    x_max: float = 4.0
    y_min: float = -4.0
    y_max: float = 4.0
    equal_aspect: bool = False
    show_grid: bool = True
    curves: list[FunctionCurveSpec] = Field(default_factory=list)
    asymptotes: list[AsymptoteSpec] = Field(default_factory=list)
    tangents: list[TangentSpec] = Field(default_factory=list)
    points: list[LabeledPoint2D] = Field(default_factory=list)
    shaded_regions: list[ShadedIntegralSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_bounds_and_expressions(self) -> FunctionPlotSpec:
        if self.x_max <= self.x_min:
            raise ValueError("x_max must be strictly greater than x_min.")
        if self.y_max <= self.y_min:
            raise ValueError("y_max must be strictly greater than y_min.")
        probe = np.linspace(self.x_min, self.x_max, 8)
        for c in self.curves:
            evaluate_math_expr_safe(c.expression, probe)
        for asym in self.asymptotes:
            evaluate_math_expr_safe(asym.value_or_expr, probe)
        for tang in self.tangents:
            evaluate_math_expr_safe(tang.func_expression, probe)
        for reg in self.shaded_regions:
            evaluate_math_expr_safe(reg.expr_top, probe)
            evaluate_math_expr_safe(reg.expr_bottom, probe)
        return self


def render_function_plot(
    spec: FunctionPlotSpec,
    *,
    output_svg_path: str | Path | None = None,
    output_png_path: str | Path | None = None,
    dpi: int = 160,
) -> str:
    """Render `FunctionPlotSpec` via Matplotlib (`Agg`) and return clean inline SVG markup."""
    fig, ax = plt.subplots(figsize=(6.6, 4.8), dpi=dpi)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    if spec.show_grid:
        ax.grid(True, which="both", linestyle=":", linewidth=0.7, color="#cbd5e1", alpha=0.9)

    # Classic French orthonormal axes through (0, 0)
    ax.axhline(0, color="#0f172a", linewidth=1.2, zorder=2)
    ax.axvline(0, color="#0f172a", linewidth=1.2, zorder=2)

    y_span = spec.y_max - spec.y_min
    jump_threshold = max(25.0, y_span * 3.5)

    # 1. Shaded integral areas
    for reg in spec.shaded_regions:
        xa, xb = min(reg.a, reg.b), max(reg.a, reg.b)
        xs = np.linspace(xa, xb, 400)
        y_top = evaluate_math_expr_safe(reg.expr_top, xs)
        y_bot = evaluate_math_expr_safe(reg.expr_bottom, xs)
        valid = np.isfinite(y_top) & np.isfinite(y_bot)
        if np.any(valid):
            ax.fill_between(
                xs[valid],
                y_bot[valid],
                y_top[valid],
                color=reg.color,
                alpha=reg.alpha,
                label=reg.label or None,
                zorder=1,
            )

    # 2. Asymptotes
    xs_full = np.linspace(spec.x_min, spec.x_max, 600)
    for asym in spec.asymptotes:
        if asym.kind == "vertical":
            xv = float(evaluate_math_expr_safe(asym.value_or_expr, 0.0)[0])
            ax.axvline(
                xv,
                color=asym.color,
                linestyle="--",
                linewidth=1.35,
                label=asym.label or None,
                zorder=3,
            )
        elif asym.kind == "horizontal":
            yv = float(evaluate_math_expr_safe(asym.value_or_expr, 0.0)[0])
            ax.axhline(
                yv,
                color=asym.color,
                linestyle="--",
                linewidth=1.35,
                label=asym.label or None,
                zorder=3,
            )
        else:
            ya = evaluate_math_expr_safe(asym.value_or_expr, xs_full)
            ax.plot(
                xs_full,
                ya,
                color=asym.color,
                linestyle="--",
                linewidth=1.35,
                label=asym.label or None,
                zorder=3,
            )

    # 3. Function curves (masking vertical asymptote jumps cleanly)
    ls_map = {"solid": "-", "dashed": "--", "dotted": ":"}
    for curve in spec.curves:
        c_min = max(spec.x_min, curve.domain_min) if curve.domain_min is not None else spec.x_min
        c_max = min(spec.x_max, curve.domain_max) if curve.domain_max is not None else spec.x_max
        if c_max <= c_min:
            continue
        xs = np.linspace(c_min, c_max, 1200)
        ys = evaluate_math_expr_safe(curve.expression, xs)
        ys_plot = ys.copy()
        ys_plot[~np.isfinite(ys_plot)] = np.nan
        diffs = np.abs(np.diff(ys_plot))
        jump_idx = np.where(diffs > jump_threshold)[0]
        ys_plot[jump_idx] = np.nan
        ax.plot(
            xs,
            ys_plot,
            color=curve.color,
            linestyle=ls_map.get(curve.linestyle, "-"),
            linewidth=curve.linewidth,
            label=curve.label or None,
            zorder=4,
        )

    # 4. Numerical tangents at x0
    for tang in spec.tangents:
        h = 1e-5
        vals = evaluate_math_expr_safe(
            tang.func_expression,
            np.array([tang.x0 - h, tang.x0, tang.x0 + h], dtype=np.float64),
        )
        if np.all(np.isfinite(vals)):
            y0 = float(vals[1])
            slope = float((vals[2] - vals[0]) / (2.0 * h))
            xt = np.linspace(tang.x0 - tang.half_length, tang.x0 + tang.half_length, 100)
            yt = y0 + slope * (xt - tang.x0)
            ax.plot(
                xt,
                yt,
                color=tang.color,
                linestyle="-.",
                linewidth=1.5,
                label=tang.label or None,
                zorder=4,
            )
            ax.scatter([tang.x0], [y0], color=tang.color, s=28, zorder=5)

    # 5. Labeled points
    for pt in spec.points:
        ax.scatter([pt.x], [pt.y], color=pt.color, s=34, zorder=6)
        ax.annotate(
            pt.label,
            (pt.x, pt.y),
            xytext=(pt.x + pt.dx, pt.y + pt.dy),
            fontsize=10,
            fontweight="bold",
            color=pt.color,
            zorder=7,
        )

    ax.set_xlim(spec.x_min, spec.x_max)
    ax.set_ylim(spec.y_min, spec.y_max)
    if spec.equal_aspect:
        ax.set_aspect("equal", adjustable="box")
    if spec.title:
        ax.set_title(spec.title, fontsize=11, fontweight="bold", pad=8)

    handles, labels = ax.get_legend_handles_labels()
    if handles and any(labels):
        ax.legend(loc="best", fontsize=8.5, framealpha=0.92)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.tight_layout()

    svg_buf = io.StringIO()
    fig.savefig(svg_buf, format="svg", bbox_inches="tight")
    svg_str = svg_buf.getvalue()

    if output_svg_path is not None:
        p_svg = Path(output_svg_path).expanduser().resolve()
        p_svg.parent.mkdir(parents=True, exist_ok=True)
        p_svg.write_text(svg_str, encoding="utf-8")

    if output_png_path is not None:
        p_png = Path(output_png_path).expanduser().resolve()
        p_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p_png, format="png", dpi=dpi, bbox_inches="tight")

    plt.close(fig)
    # Strip XML declaration preamble so SVG embeds cleanly inline in HTML5
    idx_svg = svg_str.find("<svg")
    return svg_str[idx_svg:] if idx_svg >= 0 else svg_str


# ===========================================================================
# 3. FRENCH TABLEAU DE VARIATIONS DETERMINISTIC SVG RENDERER
# ===========================================================================


class SignRowSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = "f'(x)"
    signs: list[Literal["+", "-"]] = Field(
        min_length=1,
        description="Sign on each sub-interval; length must equal len(x_values) - 1.",
    )
    boundary_symbols: list[Literal["0", "||", "none"]] = Field(
        default_factory=list,
        description="Optional markers at each x_values[i] (length == len(x_values), e.g. ['none', '0', '||']).",
    )

    @model_validator(mode="before")
    @classmethod
    def _coerce_empty_boundary_symbol(cls, data: object) -> object:
        if isinstance(data, dict) and "boundary_symbols" in data and isinstance(data["boundary_symbols"], list):
            data = dict(data)
            data["boundary_symbols"] = [
                ("none" if s == "" else s) for s in data["boundary_symbols"]
            ]
        return data


class VariationRowSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = "f(x)"
    directions: list[Literal["up", "down"]] = Field(
        min_length=1,
        description="'up' (croissante) or 'down' (décroissante) on each sub-interval.",
    )
    values: list[str] = Field(
        min_length=2,
        description="Limit or extremum label at each x_values[i] (use 'left | right' around '||').",
    )
    forbidden_indices: list[int] = Field(
        default_factory=list,
        description="0-based indices into x_values where f is undefined (renders double vertical bar '||').",
    )


class VariationTableSpec(BaseModel):
    """Structured specification for a French *tableau de variations*."""

    model_config = ConfigDict(extra="forbid")

    variable: str = "x"
    x_values: list[str] = Field(min_length=2)
    sign_rows: list[SignRowSpec] = Field(default_factory=list)
    variation_row: VariationRowSpec | None = None

    @model_validator(mode="after")
    def _check_lengths(self) -> VariationTableSpec:
        n_intervals = len(self.x_values) - 1
        for sr in self.sign_rows:
            if len(sr.signs) != n_intervals:
                raise ValueError(
                    f"SignRow '{sr.label}' has {len(sr.signs)} signs, expected {n_intervals}."
                )
            if sr.boundary_symbols and len(sr.boundary_symbols) != len(self.x_values):
                raise ValueError(
                    f"SignRow '{sr.label}' boundary_symbols must have length {len(self.x_values)}."
                )
        if self.variation_row is not None:
            if len(self.variation_row.directions) != n_intervals:
                raise ValueError(
                    f"variation_row has {len(self.variation_row.directions)} directions, expected {n_intervals}."
                )
            if len(self.variation_row.values) != len(self.x_values):
                raise ValueError(
                    f"variation_row has {len(self.variation_row.values)} values, expected {len(self.x_values)}."
                )
        return self


def render_variation_table_svg(spec: VariationTableSpec) -> str:
    """Render a crisp, publication-grade French *tableau de variations* in pure SVG."""
    n_pts = len(spec.x_values)
    n_int = n_pts - 1
    left_col_w = 115
    interval_w = 155
    pad_x = 36
    total_w = left_col_w + pad_x * 2 + n_int * interval_w

    header_h = 44
    sign_h = 42
    var_h = 112 if spec.variation_row else 0
    total_h = header_h + len(spec.sign_rows) * sign_h + var_h

    def _x_pos(i: int) -> float:
        return left_col_w + pad_x + i * interval_w

    elems: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total_w} {total_h}" '
        f'width="100%" style="max-width:{total_w}px;background:#ffffff;font-family:Georgia,serif;">',
        "<defs>",
        '<marker id="vt-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">',
        '<path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#1e293b"/>',
        "</marker>",
        "</defs>",
        f'<rect x="1" y="1" width="{total_w - 2}" height="{total_h - 2}" rx="4" fill="#ffffff" stroke="#0f172a" stroke-width="1.6"/>',
        f'<line x1="{left_col_w}" y1="1" x2="{left_col_w}" y2="{total_h - 1}" stroke="#0f172a" stroke-width="1.5"/>',
        f'<line x1="1" y1="{header_h}" x2="{total_w - 1}" y2="{header_h}" stroke="#0f172a" stroke-width="1.5"/>',
        f'<text x="{left_col_w / 2:.1f}" y="{header_h / 2 + 5:.1f}" text-anchor="middle" font-size="16" font-style="italic" fill="#0f172a">{html.escape(spec.variable)}</text>',
    ]

    for i, xv in enumerate(spec.x_values):
        elems.append(
            f'<text x="{_x_pos(i):.1f}" y="{header_h / 2 + 5:.1f}" text-anchor="middle" font-size="14" fill="#0f172a">{html.escape(xv)}</text>'
        )

    cur_y = header_h
    for sr in spec.sign_rows:
        row_bot = cur_y + sign_h
        mid_y = cur_y + sign_h / 2
        elems.append(
            f'<line x1="1" y1="{row_bot}" x2="{total_w - 1}" y2="{row_bot}" stroke="#0f172a" stroke-width="1.3"/>'
        )
        elems.append(
            f'<text x="{left_col_w / 2:.1f}" y="{mid_y + 5:.1f}" text-anchor="middle" font-size="15" font-style="italic" fill="#0f172a">{html.escape(sr.label)}</text>'
        )

        for k, sgn in enumerate(sr.signs):
            cx = (_x_pos(k) + _x_pos(k + 1)) / 2.0
            color = "#15803d" if sgn == "+" else "#b91c1c"
            elems.append(
                f'<text x="{cx:.1f}" y="{mid_y + 6:.1f}" text-anchor="middle" font-size="18" font-weight="bold" fill="{color}">{html.escape(sgn)}</text>'
            )

        for i in range(n_pts):
            sym = sr.boundary_symbols[i] if i < len(sr.boundary_symbols) else ("0" if 0 < i < n_pts - 1 else "")
            bx = _x_pos(i)
            if sym == "||":
                elems.append(
                    f'<line x1="{bx - 2.5:.1f}" y1="{cur_y + 2}" x2="{bx - 2.5:.1f}" y2="{row_bot - 2}" stroke="#dc2626" stroke-width="1.4"/>'
                    f'<line x1="{bx + 2.5:.1f}" y1="{cur_y + 2}" x2="{bx + 2.5:.1f}" y2="{row_bot - 2}" stroke="#dc2626" stroke-width="1.4"/>'
                )
            elif sym == "0":
                elems.append(
                    f'<line x1="{bx:.1f}" y1="{cur_y + 2}" x2="{bx:.1f}" y2="{row_bot - 2}" stroke="#94a3b8" stroke-width="1" stroke-dasharray="3,3"/>'
                    f'<circle cx="{bx:.1f}" cy="{mid_y:.1f}" r="9" fill="#ffffff"/>'
                    f'<text x="{bx:.1f}" y="{mid_y + 5:.1f}" text-anchor="middle" font-size="14" font-weight="bold" fill="#0f172a">0</text>'
                )
        cur_y = row_bot

    if spec.variation_row is not None:
        vr = spec.variation_row
        top_y = cur_y + 24
        bot_y = cur_y + var_h - 18
        mid_row_y = cur_y + var_h / 2
        elems.append(
            f'<text x="{left_col_w / 2:.1f}" y="{mid_row_y + 5:.1f}" text-anchor="middle" font-size="15" font-style="italic" fill="#0f172a">{html.escape(vr.label)}</text>'
        )

        # Determine vertical placement (high vs low) at each boundary
        for i in range(n_pts):
            bx = _x_pos(i)
            val_txt = vr.values[i]
            is_forb = i in vr.forbidden_indices
            if is_forb:
                elems.append(
                    f'<line x1="{bx - 3:.1f}" y1="{cur_y + 2}" x2="{bx - 3:.1f}" y2="{cur_y + var_h - 2}" stroke="#dc2626" stroke-width="1.5"/>'
                    f'<line x1="{bx + 3:.1f}" y1="{cur_y + 2}" x2="{bx + 3:.1f}" y2="{cur_y + var_h - 2}" stroke="#dc2626" stroke-width="1.5"/>'
                )
                if "|" in val_txt:
                    left_v, right_v = [p.strip() for p in val_txt.split("|", 1)]
                    if i > 0:
                        ly = top_y if vr.directions[i - 1] == "up" else bot_y
                        elems.append(
                            f'<text x="{bx - 10:.1f}" y="{ly:.1f}" text-anchor="end" font-size="13" fill="#0f172a">{html.escape(left_v)}</text>'
                        )
                    if i < n_int:
                        ry = bot_y if vr.directions[i] == "up" else top_y
                        elems.append(
                            f'<text x="{bx + 10:.1f}" y="{ry:.1f}" text-anchor="start" font-size="13" fill="#0f172a">{html.escape(right_v)}</text>'
                        )
                elif val_txt:
                    vy = bot_y if (i < n_int and vr.directions[i] == "up") else top_y
                    offset_x = 12 if i == 0 else (-12 if i == n_pts - 1 else 12)
                    anchor = "start" if offset_x > 0 else "end"
                    elems.append(
                        f'<text x="{bx + offset_x:.1f}" y="{vy:.1f}" text-anchor="{anchor}" font-size="13" fill="#0f172a">{html.escape(val_txt)}</text>'
                    )
            else:
                if i == 0:
                    vy = bot_y if vr.directions[0] == "up" else top_y
                else:
                    vy = top_y if vr.directions[i - 1] == "up" else bot_y
                elems.append(
                    f'<text x="{bx:.1f}" y="{vy:.1f}" text-anchor="middle" font-size="14" font-weight="bold" fill="#0f172a">{html.escape(val_txt)}</text>'
                )

        # Draw arrows between consecutive x positions
        margin_arrow = 28.0
        for k, direction in enumerate(vr.directions):
            x1 = _x_pos(k) + margin_arrow
            x2 = _x_pos(k + 1) - margin_arrow
            if direction == "up":
                y1, y2 = bot_y - 6, top_y + 4
            else:
                y1, y2 = top_y + 4, bot_y - 6
            elems.append(
                f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                f'stroke="#1e293b" stroke-width="1.7" marker-end="url(#vt-arrow)"/>'
            )

    elems.append("</svg>")
    return "\n".join(elems)


# ===========================================================================
# 4. EUCLIDEAN / COMPLEX PLANE GEOMETRY & PROBABILITY TREE SVG RENDERERS
# ===========================================================================


class GeoPointSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    x: float
    y: float
    label: str | None = None
    dx_px: float = 8.0
    dy_px: float = -8.0
    color: str = "#0f172a"


class GeoSegmentSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    p1: str
    p2: str
    kind: Literal["segment", "line", "ray", "vector"] = "segment"
    dashed: bool = False
    color: str = "#1d4ed8"
    tick_marks: int = Field(default=0, ge=0, le=3)
    label: str = ""


class GeoCircleSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    center: str
    radius: float = Field(ge=0.05)
    dashed: bool = False
    color: str = "#7c3aed"
    label: str = ""


class GeoPolygonSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vertices: list[str] = Field(min_length=3)
    color: str = "#2563eb"
    fill_opacity: float = Field(default=0.08, ge=0.0, le=0.6)


class RightAngleMarkerSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vertex: str
    through_a: str
    through_b: str
    size_px: float = Field(default=13.0, ge=6.0, le=30.0)


class AngleArcSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vertex: str
    ray_a: str
    ray_b: str
    label: str = ""
    radius_px: float = Field(default=28.0, ge=12.0, le=60.0)
    color: str = "#d97706"


class GeometrySvgSpec(BaseModel):
    """Structured specification for 2D Euclidean & Complex-Plane Baccalaureate figures."""

    model_config = ConfigDict(extra="forbid")

    title: str = ""
    x_min: float = -4.0
    x_max: float = 4.0
    y_min: float = -4.0
    y_max: float = 4.0
    show_axes: bool = True
    show_grid: bool = True
    points: list[GeoPointSpec] = Field(default_factory=list)
    segments: list[GeoSegmentSpec] = Field(default_factory=list)
    circles: list[GeoCircleSpec] = Field(default_factory=list)
    polygons: list[GeoPolygonSpec] = Field(default_factory=list)
    right_angles: list[RightAngleMarkerSpec] = Field(default_factory=list)
    angle_arcs: list[AngleArcSpec] = Field(default_factory=list)


def render_geometry_svg(spec: GeometrySvgSpec) -> str:
    """Render a crisp orthonormal 2D Euclidean / complex-plane figure in SVG."""
    span_x = max(0.5, spec.x_max - spec.x_min)
    span_y = max(0.5, spec.y_max - spec.y_min)
    scale = min(460.0 / span_x, 420.0 / span_y)
    pad = 32.0
    width = int(round(span_x * scale + 2 * pad))
    height = int(round(span_y * scale + 2 * pad))

    def _to_px(x: float, y: float) -> tuple[float, float]:
        return (pad + (x - spec.x_min) * scale, height - pad - (y - spec.y_min) * scale)

    pts_map: dict[str, tuple[float, float]] = {p.name: (p.x, p.y) for p in spec.points}
    if "O" not in pts_map:
        pts_map["O"] = (0.0, 0.0)

    elems: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" style="max-width:{width}px;background:#ffffff;font-family:Georgia,serif;">',
        "<defs>",
        '<marker id="geo-vec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto">',
        '<path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#0f172a"/>',
        "</marker>",
        "</defs>",
        f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="6" fill="#ffffff" stroke="#cbd5e1"/>',
    ]

    if spec.show_grid:
        for gx in range(math.ceil(spec.x_min), math.floor(spec.x_max) + 1):
            px, _ = _to_px(gx, 0)
            elems.append(
                f'<line x1="{px:.1f}" y1="{pad}" x2="{px:.1f}" y2="{height - pad}" stroke="#e2e8f0" stroke-width="1"/>'
            )
        for gy in range(math.ceil(spec.y_min), math.floor(spec.y_max) + 1):
            _, py = _to_px(0, gy)
            elems.append(
                f'<line x1="{pad}" y1="{py:.1f}" x2="{width - pad}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
            )

    if spec.show_axes:
        ox, oy = _to_px(0.0, 0.0)
        if pad <= oy <= height - pad:
            elems.append(
                f'<line x1="{pad}" y1="{oy:.1f}" x2="{width - pad}" y2="{oy:.1f}" stroke="#475569" stroke-width="1.3" marker-end="url(#geo-vec)"/>'
            )
        if pad <= ox <= width - pad:
            elems.append(
                f'<line x1="{ox:.1f}" y1="{height - pad}" x2="{ox:.1f}" y2="{pad}" stroke="#475569" stroke-width="1.3" marker-end="url(#geo-vec)"/>'
            )

    # Polygons
    for poly in spec.polygons:
        coords = [_to_px(*pts_map[v]) for v in poly.vertices if v in pts_map]
        if len(coords) >= 3:
            pts_attr = " ".join(f"{cx:.1f},{cy:.1f}" for cx, cy in coords)
            elems.append(
                f'<polygon points="{pts_attr}" fill="{poly.color}" fill-opacity="{poly.fill_opacity}" stroke="{poly.color}" stroke-width="1.8"/>'
            )

    # Circles
    for circ in spec.circles:
        if circ.center not in pts_map:
            continue
        cx, cy = _to_px(*pts_map[circ.center])
        r_px = circ.radius * scale
        dash = ' stroke-dasharray="5,4"' if circ.dashed else ""
        elems.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_px:.1f}" fill="none" stroke="{circ.color}" stroke-width="1.8"{dash}/>'
        )
        if circ.label:
            elems.append(
                f'<text x="{cx + r_px * 0.72 + 6:.1f}" y="{cy - r_px * 0.72 - 4:.1f}" font-size="13" font-style="italic" fill="{circ.color}">{html.escape(circ.label)}</text>'
            )

    # Right-angle squares
    for ra in spec.right_angles:
        if ra.vertex in pts_map and ra.through_a in pts_map and ra.through_b in pts_map:
            vx, vy = _to_px(*pts_map[ra.vertex])
            ax_p, ay_p = _to_px(*pts_map[ra.through_a])
            bx_p, by_p = _to_px(*pts_map[ra.through_b])
            da = math.hypot(ax_p - vx, ay_p - vy)
            db = math.hypot(bx_p - vx, by_p - vy)
            if da > 1e-6 and db > 1e-6:
                ux, uy = (ax_p - vx) / da * ra.size_px, (ay_p - vy) / da * ra.size_px
                wx, wy = (bx_p - vx) / db * ra.size_px, (by_p - vy) / db * ra.size_px
                p1x, p1y = vx + ux, vy + uy
                p2x, p2y = vx + ux + wx, vy + uy + wy
                p3x, p3y = vx + wx, vy + wy
                elems.append(
                    f'<polyline points="{p1x:.1f},{p1y:.1f} {p2x:.1f},{p2y:.1f} {p3x:.1f},{p3y:.1f}" fill="none" stroke="#dc2626" stroke-width="1.4"/>'
                )

    # Angle arcs
    for arc in spec.angle_arcs:
        if arc.vertex in pts_map and arc.ray_a in pts_map and arc.ray_b in pts_map:
            vx, vy = _to_px(*pts_map[arc.vertex])
            ax_p, ay_p = _to_px(*pts_map[arc.ray_a])
            bx_p, by_p = _to_px(*pts_map[arc.ray_b])
            ang1 = math.atan2(ay_p - vy, ax_p - vx)
            ang2 = math.atan2(by_p - vy, bx_p - vx)
            r = arc.radius_px
            sx, sy = vx + r * math.cos(ang1), vy + r * math.sin(ang1)
            ex, ey = vx + r * math.cos(ang2), vy + r * math.sin(ang2)
            diff = (ang2 - ang1 + math.pi) % (2 * math.pi) - math.pi
            sweep = 1 if diff >= 0 else 0
            elems.append(
                f'<path d="M {sx:.1f} {sy:.1f} A {r:.1f} {r:.1f} 0 0 {sweep} {ex:.1f} {ey:.1f}" fill="none" stroke="{arc.color}" stroke-width="1.5"/>'
            )
            if arc.label:
                mid_ang = ang1 + diff * 0.5
                lx = vx + (r + 14) * math.cos(mid_ang)
                ly = vy + (r + 14) * math.sin(mid_ang)
                elems.append(
                    f'<text x="{lx:.1f}" y="{ly + 4:.1f}" text-anchor="middle" font-size="12" fill="{arc.color}">{html.escape(arc.label)}</text>'
                )

    # Segments, lines, rays, vectors
    for seg in spec.segments:
        if seg.p1 not in pts_map or seg.p2 not in pts_map:
            continue
        x1, y1 = _to_px(*pts_map[seg.p1])
        x2, y2 = _to_px(*pts_map[seg.p2])
        dx, dy = x2 - x1, y2 - y1
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            continue
        draw_x1, draw_y1, draw_x2, draw_y2 = x1, y1, x2, y2
        if seg.kind == "line":
            ux, uy = dx / dist, dy / dist
            draw_x1, draw_y1 = x1 - ux * 600, y1 - uy * 600
            draw_x2, draw_y2 = x2 + ux * 600, y2 + uy * 600
        elif seg.kind == "ray":
            ux, uy = dx / dist, dy / dist
            draw_x2, draw_y2 = x2 + ux * 600, y2 + uy * 600

        dash = ' stroke-dasharray="6,4"' if seg.dashed else ""
        marker = ' marker-end="url(#geo-vec)"' if seg.kind == "vector" else ""
        elems.append(
            f'<line x1="{draw_x1:.1f}" y1="{draw_y1:.1f}" x2="{draw_x2:.1f}" y2="{draw_y2:.1f}" '
            f'stroke="{seg.color}" stroke-width="1.9"{dash}{marker}/>'
        )
        if seg.tick_marks > 0:
            mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            nx, ny = -dy / dist * 5.5, dx / dist * 5.5
            tx, ty = dx / dist * 3.5, dy / dist * 3.5
            for t_i in range(seg.tick_marks):
                offset = (t_i - (seg.tick_marks - 1) / 2.0) * 1.4
                cx, cy = mx + offset * tx, my + offset * ty
                elems.append(
                    f'<line x1="{cx - nx:.1f}" y1="{cy - ny:.1f}" x2="{cx + nx:.1f}" y2="{cy + ny:.1f}" stroke="{seg.color}" stroke-width="1.6"/>'
                )

    # Points & labels
    for pt in spec.points:
        px, py = _to_px(pt.x, pt.y)
        lbl = pt.label if pt.label is not None else pt.name
        elems.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.6" fill="{pt.color}"/>')
        elems.append(
            f'<text x="{px + pt.dx_px:.1f}" y="{py + pt.dy_px:.1f}" font-size="14" font-weight="bold" font-style="italic" fill="{pt.color}">{html.escape(lbl)}</text>'
        )

    if spec.title:
        elems.append(
            f'<text x="{width / 2:.1f}" y="20" text-anchor="middle" font-size="13" font-weight="bold" fill="#0f172a">{html.escape(spec.title)}</text>'
        )

    elems.append("</svg>")
    return "\n".join(elems)


class ProbBranchNode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_label: str
    probability_label: str
    children: list[ProbBranchNode] = Field(default_factory=list)


ProbBranchNode.model_rebuild()


class ProbabilityTreeSpec(BaseModel):
    """Structured specification for a French weighted probability tree (*arbre pondéré*)."""

    model_config = ConfigDict(extra="forbid")

    root_label: str = "Ω"
    branches: list[ProbBranchNode] = Field(min_length=1)


def render_probability_tree_svg(spec: ProbabilityTreeSpec) -> str:
    """Render a deterministic French *arbre pondéré* in SVG."""

    def _leaf_count(node: ProbBranchNode) -> int:
        if not node.children:
            return 1
        return sum(_leaf_count(ch) for ch in node.children)

    def _max_depth(nodes: list[ProbBranchNode]) -> int:
        if not nodes:
            return 0
        return 1 + max(_max_depth(n.children) for n in nodes)

    total_leaves = max(2, sum(_leaf_count(b) for b in spec.branches))
    depth = max(1, _max_depth(spec.branches))
    level_w = 185
    leaf_h = 56
    width = 90 + depth * level_w
    height = max(160, 40 + total_leaves * leaf_h)

    elems: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" style="max-width:{width}px;background:#ffffff;font-family:Georgia,serif;">',
        f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="6" fill="#ffffff" stroke="#cbd5e1"/>',
    ]

    root_x = 42.0
    root_y = height / 2.0
    elems.append(
        f'<circle cx="{root_x:.1f}" cy="{root_y:.1f}" r="15" fill="#eff6ff" stroke="#1d4ed8" stroke-width="1.5"/>'
        f'<text x="{root_x:.1f}" y="{root_y + 5:.1f}" text-anchor="middle" font-size="14" font-weight="bold" fill="#1e3a8a">{html.escape(spec.root_label)}</text>'
    )

    def _draw_children(
        px: float,
        py: float,
        nodes: list[ProbBranchNode],
        level: int,
        y_top: float,
        y_bot: float,
    ) -> None:
        total_sub = sum(_leaf_count(n) for n in nodes)
        cur_top = y_top
        nx = root_x + level * level_w
        for nd in nodes:
            w_leaves = _leaf_count(nd)
            span = (y_bot - y_top) * (w_leaves / float(total_sub))
            ny = cur_top + span / 2.0

            # Branch line from parent to node
            elems.append(
                f'<line x1="{px + 18:.1f}" y1="{py:.1f}" x2="{nx - 22:.1f}" y2="{ny:.1f}" stroke="#334155" stroke-width="1.6"/>'
            )
            # Probability label on midpoint
            mx = (px + 18 + nx - 22) / 2.0
            my = (py + ny) / 2.0 - 6.0
            elems.append(
                f'<rect x="{mx - 20:.1f}" y="{my - 11:.1f}" width="40" height="16" rx="3" fill="#ffffff" fill-opacity="0.92"/>'
                f'<text x="{mx:.1f}" y="{my + 1:.1f}" text-anchor="middle" font-size="12" fill="#0f766e" font-weight="bold">{html.escape(nd.probability_label)}</text>'
            )
            # Event badge
            elems.append(
                f'<rect x="{nx - 20:.1f}" y="{ny - 14:.1f}" width="40" height="28" rx="6" fill="#f8fafc" stroke="#475569" stroke-width="1.4"/>'
                f'<text x="{nx:.1f}" y="{ny + 5:.1f}" text-anchor="middle" font-size="14" font-weight="bold" font-style="italic" fill="#0f172a">{html.escape(nd.event_label)}</text>'
            )
            if nd.children:
                _draw_children(nx, ny, nd.children, level + 1, cur_top, cur_top + span)
            cur_top += span

    _draw_children(root_x, root_y, spec.branches, 1, 20.0, height - 20.0)
    elems.append("</svg>")
    return "\n".join(elems)
