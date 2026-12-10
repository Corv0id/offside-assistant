# Semi-Automated Offside Assistant

A local tool that decides whether a receiver was in an offside position from a single broadcast frame. You pick the
frame where the ball is played and click the receiver; the tool calibrates the camera, finds every player, applies the
offside law in metres on a top-down pitch, and returns **offside**, **onside** or **too close to call**, the last when
the margin is inside this situation's own measurement uncertainty.

![Result: offside line on the frame and the top-down view](docs/figures/result.jpg)

Semi-automated is a deliberate design choice. The kick frame and the receiver are human judgements, exactly as in
real semi-automated VAR, and so is the calibration and the second-last defender whenever the machine is unsure. What
the tool adds is measurement: positions in metres, the Law applied without error, and an honest error band.

## How it works

```
kick frame ─► pitch landmarks ─► homography ─► players & ball ─► teams ─► offside law ─► uncertainty ─► verdict
              (PnLCalib, editable)  (image ↔ metres)  (YOLO11m)     (colour)  (Law 11)      (Monte Carlo)
```

1. **Pitch landmarks.** [PnLCalib](https://github.com/mguti97/PnLCalib) solves the broadcast camera from pitch
   keypoints and line ends. The 32 landmarks of the pitch model are projected through that camera and shown as
   draggable handles, so a near-miss is fixed with a drag instead of a redo.
2. **Homography.** The grass is a plane, so one 3×3 matrix maps it between the image and a 105 × 68 m pitch. It is
   fitted with RANSAC; degenerate geometry, ill-conditioning, high reprojection error and pitch lines that miss the
   painted lines are all flagged.
3. **Players and ball.** A YOLO11m detector (player, goalkeeper, referee, ball). Each player is placed at the middle of
   the bottom of their box, projected to metres.
4. **Teams.** Shirt-colour clustering (k-means in Lab). A player whose shirt matches neither team, standing in the
   defended penalty area, is the keeper.
5. **Offside law** (`pipeline/offside.py`, pure functions): the second-last opponent counts the keeper and never
   assumes the keeper is deepest; the governing line is the stricter of that defender and the ball; level is onside;
   your own half is onside; goal kicks, throw-ins and corners are not offside.
6. **Uncertainty.** 200 Monte Carlo replays jitter the landmarks (±3 px, ×3 when outside the frame), the box edges
   (±2 px) and the body part nearest the goal (±0.2 m per player), recomputing the calibration and the margin each time.
   The band is `max(2σ, 10 cm)`; a margin inside it is "too close to call", reported with the side it leans to.

### Calibration in practice

![PnLCalib calibration on a sample frame](docs/figures/calibration.jpg)

The app shows the projected pitch lines on the frame before any decision. If they sit on the painted lines you
confirm with one click; if not you drag handles, and you can zoom out to place landmarks outside the frame by
continuing the visible lines. Landmarks that do not fit the others turn red.

### Why PnLCalib

The first version used a YOLOv8x-pose keypoint model fine-tuned on 317 frames from one league. On other broadcasts it
read every marking one level too big (goal area as penalty area, penalty-area edge as halfway line, penalty arc as
centre circle). The wrong labels fit each other, so the reprojection error stayed around 1.5 px and the calibration
looked fine. A painted-line check now catches that, and PnLCalib, trained on SoccerNet-Calibration across many
broadcasts and camera angles, replaced the model: on six annotated broadcast kick frames, automatic calibration went
from **1 of 6** usable to **4 of 6**. The remaining two use manual landmarks. Set `OFFSIDE_PITCH_MODEL=yolo` to use the
old model.

## Failure modes and limits

- **Resolution.** At 360–480p one pixel near the players covers 10–15 cm of pitch, so tight calls are honestly
  uncertain. HD footage roughly halves the band.
- **Body extent.** A bounding box gives the middle of the feet; the law uses the leading foot, knee or head. This is
  modelled as ±0.2 m per player, not measured.
- **Timing.** At 25 fps a sprinting player moves about 0.3 m per frame; the kick frame is your choice.
- **Detection and teams.** A hidden defender or a mis-coloured shirt can change the second-last defender. The result
  image shows every player's team as a dot at their feet, and you can click the correct defender to override.
- **Calibration.** PnLCalib can fail on unusual pitches (tinted grass) or views showing a single line; the line check
  can miss faint lines, which is why your confirmation, or your landmarks, has the last word.
- **Attack direction.** Choose it relative to the screen. The automatic guess (from the defending keeper or team) is
  a heuristic.

## Running it

Requirements: macOS with Apple silicon (MPS; CPU works but is slow) or Linux, [uv](https://docs.astral.sh/uv/), about
1.2 GB for models.

```bash
uv sync                                   # Python 3.12 environment
uv run python scripts/fetch_models.py     # YOLO weights, PnLCalib weights (2 × 265 MB), 6 sample frames
uv run python app.py                      # Gradio app on http://127.0.0.1:7860
```

In the app: upload a clip and move the slider to the kick frame; **1** check or adjust the landmarks; **2** set the
attack direction and click the receiver; **3** optionally click the correct second-last defender. The "Annotation"
line under the verdict reproduces the situation without the UI.

Command line and evaluation:

```bash
uv run python scripts/analyze.py data/samples/sample_00.jpg --click 622 420
uv run python scripts/inspect_calibration.py --video clip.mp4 --every 25   # calibration overlays to out/
uv run python scripts/run_examples.py                                      # eval/situations.json vs expected calls
```

Tests: `uv run pytest` (fast, synthetic) and `uv run pytest -m slow` (needs the downloaded models).

## Layout

```
pipeline/   calibrate.py  homography fit, checks, line check, Calibrator
            pnlcalib.py   PnLCalib wrapper (camera → homography → landmarks)
            detect.py     YOLO wrappers           offside.py      the law
            teams.py      team split, keepers     uncertainty.py  Monte Carlo band
            analyze.py    analyze_frame()         render.py       overlays, top-down
app.py, landmark_editor.py   Gradio UI and the draggable landmark editor
third_party/pnlcalib/        PnLCalib inference code (GPL-2.0-or-later)
eval/situations.json         annotated demo situations
```

## Credits and licences

- **PnLCalib**: M. Gutiérrez-Pérez and A. Agudo, "No Bells, Just Whistles: Sports Field Registration by Leveraging
  Geometric Properties", CVPR 2024; extended as PnLCalib, [arXiv:2404.08401](https://arxiv.org/abs/2404.08401).
  Code GPL-2.0-or-later (inference subset vendored in `third_party/pnlcalib`), weights CC BY 4.0.
- **Player and pitch-keypoint models**: [martinjolif](https://huggingface.co/martinjolif) YOLO11m / YOLOv8x-pose
  fine-tunes, AGPL-3.0, built on [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- **[roboflow/sports](https://github.com/roboflow/sports)**: pitch configuration and drawing, MIT.
- **Sample frames**: Roboflow football-field-detection dataset (via martinjolif/football-pitch-detection), CC BY 4.0.

Because the YOLO weights are AGPL-3.0, this project is distributed under AGPL-3.0.
