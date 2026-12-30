# Reconstruct a RAVDESS trial from FELT

What does the face do as Actor 4 says “Dogs are sitting by the door” in
a strong, happy voice? The [Python example](../02_code/src/tools/worked_example.py)
animates 68 measured landmarks and follows the lip corner puller score
(`AU12`) through the same frames. It works from a released motion ZIP or a
single extracted CSV. You only need the original RAVDESS video if you want
to compare the reconstruction with the recording.

## Run the example

Download `02_smoothed_motion.zip` from [FELT v2 on Zenodo](https://zenodo.org/records/25732524).
Save the ZIP in `01_data/` or substitute its path in the commands below.
Run the commands from the repository root. You can leave the ZIP compressed.

The first command uses a small Python environment independent of the tracking pipeline.

```sh
uv run --no-project --python 3.12 --with numpy --with pandas --with plotly python 02_code/src/tools/worked_example.py 01_data/02_smoothed_motion.zip --output 01_data/examples/trial.html
```

If you have already installed the FELT environment, run the following instead.

```sh
uv run --project 02_code --frozen python 02_code/src/tools/worked_example.py 01_data/02_smoothed_motion.zip --output 01_data/examples/trial.html
```

Open `01_data/examples/trial.html` in a browser. Select Play or drag the
slider to a frame. Hover over the orange marker to read its time and AU12
score. The HTML file works offline. To compare trials, pass a different
RAVDESS code with `--stem 01-01-01-01-02-01-04` and choose another output name.
You can also supply `01_raw_motion.zip` or an extracted trial CSV as the input.

## Load two recordings and select a condition

Run the following Python blocks in order from the repository root. Both
recordings feature Actor 4 delivering statement S2 on the first repetition.
Reading selected columns avoids loading thousands of unrelated measurements.

```python
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

archive = Path("01_data/02_smoothed_motion.zip")
stems = ["01-01-01-01-02-01-04", "01-01-03-02-02-01-04"]
factors = ["Modality", "Channel", "Emotion", "Intensity", "Statement", "Repetition", "Actor"]
x = [f"x_{i}" for i in range(68)]
y = [f"y_{i}" for i in range(68)]
columns = [*factors, "input", "frame", "Time", "AU12", "Happy", *x, *y]

trials = []
with ZipFile(archive) as z:
    for stem in stems:
        with z.open(f"02_smoothed_motion/speech/Actor_04/{stem}.csv") as csv_file:
            trials.append(pd.read_csv(csv_file, usecols=columns))

data = pd.concat(trials, ignore_index=True)
print(data[["input", *factors]].drop_duplicates().to_string(index=False))
trial = data.query("Channel == 'Speech' and Emotion == 'Happy' and Statement == 'S2'")
trial = trial.sort_values("frame").reset_index(drop=True)
```

The selected recording is `01-01-03-02-02-01-04.mp4`. Its seven fields, in
order, give `Audiovisual`, `Speech`, `Happy`, `Strong`, `S2`, `R1` and `A4`.
These labels apply to every frame. The `Happy` column is a separate model
score that can change from frame to frame. The [data dictionary](../DATA_DICTIONARY.md)
explains the other fields.

## Align a measurement with the source video

Use `input` to identify the recording and `frame` to identify a decoded
frame within it. Use both columns together to join raw and smoothed data.
When merging a table with one row per recording, use `input` as the key and
`validate="many_to_one"` with `pandas.merge`.

```python
assert trial["input"].eq("Actor_04/01-01-03-02-02-01-04.mp4").all()
assert trial["frame"].tolist() == list(range(108))
expected_seconds = trial["frame"] * 1001 / 30000
assert (trial["Time"] - expected_seconds).abs().max() < 1e-9

print(trial.loc[trial["frame"] == 30, ["frame", "Time", "AU12", "Happy"]])
```

Frame 30 is the 31st decoded image, 1.001 seconds after the first frame.
In the reference smoothed recording the AU12 score is about 0.894563 and
the model's Happy score is about 0.518206. Use `Time` for alignment in seconds.
The Py-Feat field `approx_time` only displays whole seconds.

## Reconstruct the motion

The two coordinate arrays below have shape `(108, 68)`. Each row describes
one frame. Column `i` in each array gives the horizontal and vertical pixel
coordinates of landmark `i`.

```python
import sys

sys.path.insert(0, str(Path("02_code/src").resolve()))
from tools.worked_example import animate

xs, ys = trial[x].to_numpy(), trial[y].to_numpy()
print(xs.shape, ys.shape)
print(xs[30, 0], ys[30, 0])  # Landmark 0 on source frame 30
animate(trial).show()
```

The animation keeps the axes fixed and places the image origin at the
upper left, so head movement and facial movement remain visible. Each
landmark frame and the corresponding AU12 marker come from the same row.
For timing measurements, use the exported timestamps. Browser playback
speed varies with the computer.
