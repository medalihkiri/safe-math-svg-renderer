# safe-math-svg-renderer

Deterministic, Pydantic-validated math and geometry visual renderer in Python. Converts structured JSON specs into crisp SVG/PNG visuals without ever calling `eval()`.

## Sample Outputs

| Function Plot | Variation Table | Probability Tree |
|---|---|---|
| ![Function Plot](docs/examples/function-plot.svg) | ![Variation Table](docs/examples/variation-table.svg) | ![Probability Tree](docs/examples/probability-tree.svg) |

## Capabilities

- **`FunctionPlotSpec` → `render_function_plot`**: AST-whitelisted (`sin`, `cos`, `tan`, `exp`, `ln`, `sqrt`, etc.) Matplotlib plotter supporting curves, asymptotes, tangent lines, labeled points, and shaded integrals.
- **`VariationTableSpec` → `render_variation_table_svg`**: Pure SVG variation tables with sign rows (`+` / `-` / `0`), forbidden-value double bars (`||`), and directional arrows.
- **`GeometrySvgSpec` → `render_geometry_svg`**: Pure SVG 2D Euclidean/complex-plane geometry (axes, circles, lines, segments, vectors, polygons, right angles, angle arcs, tick marks).
- **`ProbabilityTreeSpec` → `render_probability_tree_svg`**: Pure SVG weighted probability trees.

## How to Use

### 1. Install

```bash
pip install -r requirements.txt
```

### 2. Render a Function Plot

```python
from graph_renderer import FunctionPlotSpec, FunctionCurveSpec, LabeledPoint2D, render_function_plot

spec = FunctionPlotSpec(
    title="f(x) = x^2 / 2 - 1",
    x_min=-4, x_max=4, y_min=-3, y_max=6,
    curves=[FunctionCurveSpec(expression="x**2 / 2 - 1", label="f(x)", color="#E85A2A")],
    points=[LabeledPoint2D(x=0, y=-1, label="S(0,-1)")],
)
svg = render_function_plot(spec, output_svg_path="plot.svg")
```

### 3. Render a Variation Table or Probability Tree

```python
from graph_renderer import (
    VariationTableSpec, SignRowSpec, VariationRowSpec, render_variation_table_svg,
    ProbabilityTreeSpec, ProbBranchNode, render_probability_tree_svg,
)

table_svg = render_variation_table_svg(
    VariationTableSpec(
        variable="x",
        x_values=["-inf", "0", "+inf"],
        sign_rows=[SignRowSpec(label="f'(x)", signs=["-", "+"], boundary_symbols=["none", "0", "none"])],
        variation_row=VariationRowSpec(label="f(x)", directions=["down", "up"], values=["+inf", "-1", "+inf"]),
    )
)

tree_svg = render_probability_tree_svg(
    ProbabilityTreeSpec(
        root_label="Start",
        branches=[
            ProbBranchNode(event_label="A", probability_label="0.6"),
            ProbBranchNode(event_label="A'", probability_label="0.4"),
        ],
    )
)
```
