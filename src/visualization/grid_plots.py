import os

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots


def save_plotly_figure(fig, path, width=1200, height=800, scale=2):
    """Save a Plotly figure.

    By default this writes interactive HTML because this environment's Kaleido
    executable can segfault. Set PLOTLY_STATIC_EXPORT=1 to request PNG export.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    html_path = os.path.splitext(path)[0] + ".html"
    if os.environ.get("PLOTLY_STATIC_EXPORT") != "1":
        fig.write_html(html_path, include_plotlyjs="cdn")
        return html_path

    try:
        fig.write_image(path, width=width, height=height, scale=scale)
        return path
    except Exception as exc:
        fig.write_html(html_path, include_plotlyjs="cdn")
        print(f"  Plotly image export failed for {path}: {exc}")
        print(f"  Wrote interactive HTML instead: {html_path}")
        return html_path


def write_plotly_dashboard(figures, path, title="Dashboard"):
    """Write many Plotly figures into one self-contained-ish dashboard HTML.

    Parameters
    ----------
    figures : list[tuple[str, plotly.graph_objects.Figure]]
        Section title plus figure.
    path : str
        Output HTML path.
    title : str
        Browser/page title.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    parts = [
        "<!doctype html>",
        "<html>",
        "<head>",
        '<meta charset="utf-8">',
        f"<title>{title}</title>",
        "<style>",
        "body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;margin:20px;color:#23395d;background:#fff;overflow-x:hidden;}",
        "h1{font-size:28px;margin:0 0 18px;} h2{font-size:20px;margin:34px 0 10px;}",
        ".fig{border-top:1px solid #e6edf7;padding-top:12px;margin-bottom:26px;max-width:100%;overflow:hidden;}",
        ".plotly-graph-div{max-width:100%;}",
        "</style>",
        "</head>",
        "<body>",
        f"<h1>{title}</h1>",
    ]
    for i, (section_title, fig) in enumerate(figures):
        include_js = "cdn" if i == 0 else False
        parts.append(f'<section class="fig"><h2>{section_title}</h2>')
        parts.append(pio.to_html(fig, include_plotlyjs=include_js, full_html=False))
        parts.append("</section>")
    parts.extend(["</body>", "</html>"])
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    return path


def _robust_limits(arrays):
    vals = np.concatenate([np.asarray(m).ravel() for m in arrays])
    vals = vals[np.isfinite(vals)]
    positive = vals[vals > 0]
    sample = positive if positive.size else vals
    if sample.size == 0:
        return 0.0, 1.0
    vmin, vmax = np.percentile(sample, [1, 99])
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
        vmin, vmax = float(np.nanmin(sample)), float(np.nanmax(sample))
    if vmin == vmax:
        vmax = vmin + 1.0
    return float(vmin), float(vmax)


def _display_array(data, use_log=False):
    arr = np.asarray(data, dtype=float)
    if not use_log:
        return arr
    return np.sign(arr) * np.log10(1.0 + np.abs(arr))


def plot_publication_grid(data_rows, scales, row_names, cloud_name):
    return plot_multiscale_comparison(
        data_rows,
        scales,
        row_names,
        title=f"Multi-Scale Structural Analysis: {cloud_name}",
    )


def plot_multiscale_comparison(data_rows, scales, row_names, title="Multi-Scale Analysis"):
    """Build a Plotly grid of per-scale 2D maps."""
    if data_rows and isinstance(data_rows[0], np.ndarray):
        data_rows = [data_rows]
        row_names = [row_names] if isinstance(row_names, str) else row_names

    num_rows, num_cols = len(data_rows), len(scales)
    row_aspects = []
    for row_data in data_rows:
        shapes = [np.asarray(m).shape for m in row_data]
        row_aspects.append(max((shape[0] / max(shape[1], 1)) for shape in shapes))

    subplot_titles = []
    for r in range(num_rows):
        for c in range(num_cols):
            subplot_titles.append(f"R = {scales[c]:.2g}" if r == 0 else "")

    fig = make_subplots(
        rows=num_rows,
        cols=num_cols,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.025,
        vertical_spacing=0.08,
    )

    for r, row_data in enumerate(data_rows, start=1):
        row_name = row_names[r - 1]
        use_log = "energy" in row_name.lower()
        shown = [_display_array(m, use_log=use_log) for m in row_data]
        vmin, vmax = _robust_limits(shown)
        row_center = 1.0 - (r - 0.5) / num_rows

        for c, data in enumerate(shown, start=1):
            axis_index = (r - 1) * num_cols + c
            x_anchor = "x" if axis_index == 1 else f"x{axis_index}"
            fig.add_trace(
                go.Heatmap(
                    z=data,
                    colorscale="Magma",
                    zmin=vmin,
                    zmax=vmax,
                    showscale=(c == num_cols),
                    colorbar=dict(
                        title=dict(text=row_name, side="right"),
                        len=0.34 if num_rows > 1 else 0.75,
                        y=row_center,
                        x=1.015,
                        thickness=16,
                    ),
                ),
                row=r,
                col=c,
            )
            fig.update_xaxes(visible=False, constrain="domain", row=r, col=c)
            fig.update_yaxes(
                visible=False,
                autorange="reversed",
                scaleanchor=x_anchor,
                scaleratio=1,
                constrain="domain",
                row=r,
                col=c,
            )

        fig.add_annotation(
            text=row_name,
            xref="paper",
            yref="paper",
            x=-0.025,
            y=row_center,
            showarrow=False,
            textangle=-90,
            font=dict(size=13),
        )

    panel_width = 240
    plot_width = max(panel_width * num_cols + 220, 760)
    plot_height = max(int(sum(panel_width * aspect for aspect in row_aspects) + 150), 420)

    fig.update_layout(
        title=title,
        template="plotly_white",
        width=plot_width,
        height=plot_height,
        margin=dict(l=72, r=112, t=75, b=35),
    )
    return fig
