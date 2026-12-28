"""Load a released FELT trial and animate the measured landmarks with AU12."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.release_metadata import FACTORS, factor_labels

EXAMPLE = "01-01-03-02-02-01-04"
X = [f"x_{i}" for i in range(68)]
Y = [f"y_{i}" for i in range(68)]
COLUMNS = [*FACTORS, "input", "frame", "Time", "AU12", "Happy", *X, *Y]


def load_trial(source: Path, stem: str | None = None) -> pd.DataFrame:
    """Read one trial, selecting the same columns from raw or smoothed data."""
    if source.suffix.lower() == ".zip":
        stem = stem or EXAMPLE
        with ZipFile(source) as archive:
            matches = [n for n in archive.namelist() if Path(n).name == f"{stem}.csv"]
            if len(matches) != 1:
                raise ValueError(f"Expected one {stem}.csv in {source}, found {len(matches)}")
            with archive.open(matches[0]) as stream:
                data = pd.read_csv(stream, usecols=COLUMNS)
    else:
        if stem is not None and source.stem != stem:
            raise ValueError("The CSV filename and --stem disagree")
        stem = source.stem
        data = pd.read_csv(source, usecols=COLUMNS)

    # Decode the original RAVDESS filename and check all rows against it.
    labels = dict(zip(FACTORS, factor_labels(stem), strict=True))
    labels["input"] = f"Actor_{stem[-2:]}/{stem}.mp4"
    for name, value in labels.items():
        if not data[name].eq(value).all():
            raise ValueError(f"{name} does not match {stem}")

    # A zero-based frame indexes both the FELT row and the decoded source video.
    if data.empty or not np.array_equal(data["frame"], np.arange(len(data))):
        raise ValueError("Expected consecutive frames starting at zero")
    if not np.allclose(data["Time"], data["frame"] * 1001 / 30000, rtol=0, atol=5e-10):
        raise ValueError("Time does not match the RAVDESS frame rate")
    return data


def animate(data: pd.DataFrame) -> go.Figure:
    """Show each observed frame at a fixed pixel scale and mark its AU12 score."""
    x, y = data[X].to_numpy(), data[Y].to_numpy()
    times, au = data["Time"].to_numpy(), data["AU12"].to_numpy()
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.4, 0.6],
        horizontal_spacing=0.12,
        subplot_titles=("68 facial landmarks", "AU12 · Lip corner puller"),
    )
    face = go.Scatter(
        mode="markers",
        marker={"size": 6, "color": "#067B78"},
        hovertemplate="Landmark %{pointNumber}<extra></extra>",
    )
    dot = go.Scatter(
        mode="markers",
        marker={"size": 13, "color": "#CE4820"},
        hovertemplate="%{x:.6f} s · AU12 %{y:.4f}<extra></extra>",
    )
    fig.add_trace(face.update(x=x[0], y=y[0]), row=1, col=1)
    fig.add_trace(
        go.Scatter(
            x=times,
            y=au,
            mode="lines",
            line_color="#153F60",
            hovertemplate="%{x:.6f} s · AU12 %{y:.4f}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(dot.update(x=[times[0]], y=[au[0]]), row=1, col=2)

    # Pixel y increases down the image. Keep both axes fixed across the trial.
    fig.update_xaxes(range=[x.min() - 12, x.max() + 12], visible=False, row=1, col=1)
    fig.update_yaxes(
        range=[y.max() + 12, y.min() - 12], visible=False, scaleanchor="x", row=1, col=1
    )
    fig.update_xaxes(title="Time (s)", range=[-0.15, times[-1] + 0.15], row=1, col=2)
    fig.update_yaxes(title="Model score", range=[-0.04, 1.04], row=1, col=2)

    # Update just the face and the marker. Both come from the same CSV row.
    fig.frames = [
        go.Frame(
            name=str(i),
            traces=[0, 2],
            data=[
                go.Scatter(x=x[i], y=y[i]),
                go.Scatter(x=[times[i]], y=[au[i]]),
            ],
        )
        for i in range(len(data))
    ]
    instant = {"mode": "immediate", "transition": {"duration": 0}, "frame": {"duration": 0}}
    playback = dict(instant, fromcurrent=True, frame={"duration": 1001 / 30, "redraw": False})
    steps = [
        {"label": str(i), "method": "animate", "args": [[str(i)], instant]}
        for i in range(len(data))
    ]
    fig.update_layout(
        title=" · ".join(data.iloc[0][list(FACTORS)]),
        template="plotly_white",
        showlegend=False,
        height=540,
        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "x": 0,
                "xanchor": "left",
                "y": -0.18,
                "buttons": [
                    {"label": "Play", "method": "animate", "args": [None, playback]},
                    {"label": "Pause", "method": "animate", "args": [[None], instant]},
                ],
            }
        ],
        sliders=[
            {
                "x": 0.19,
                "len": 0.81,
                "y": -0.15,
                "steps": steps,
                "currentvalue": {"prefix": "Frame "},
            }
        ],
    )
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Either motion ZIP or an extracted trial CSV")
    parser.add_argument("--stem", help=f"RAVDESS trial code inside a ZIP (default {EXAMPLE})")
    parser.add_argument("--output", type=Path, required=True, help="Output HTML file")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".html" or args.output.resolve() == args.source.resolve():
        parser.error("Choose a separate .html output file")
    trial = load_trial(args.source, args.stem)
    print(trial.iloc[0][["input", *FACTORS]].to_string())
    print(
        trial.loc[trial.frame.isin([0, 30]), ["frame", "Time", "AU12", "Happy"]].to_string(
            index=False
        )
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    animate(trial).write_html(args.output, auto_play=False)
    print(f"Open {args.output} to explore {len(trial)} frames.")


if __name__ == "__main__":
    main()
