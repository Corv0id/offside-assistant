# Semi-Automated Offside Assistant

> Single source of truth for this project. Claude updates it after every task (next-task skill).
> Fresh session? Read this file + `git log --oneline -10`, then say "next task".

## Summary
A local tool that, given a football broadcast clip, a human-selected kick frame and a clicked receiver,
decides whether the receiver was in an offside position. It draws the offside line in perspective on the
frame and on a top-down pitch. It returns "too close to call" when the margin falls inside an uncertainty
band estimated per situation by perturbing the pitch keypoints. Semi-automated is a deliberate design choice:
the human picks the kick frame and the receiver, as in real semi-automated VAR.
Done = a local Gradio demo that works on 5–6 example situations, plus a README that explains the pipeline
and the homography approach. Out of scope for v1: HF Space deployment, dataset/model repos, model cards,
written report, CoreML export, a 30–50 situation labeled set, formal ablations, multi-detector benchmark.

## Architecture notes
- Stack: Python 3.12 managed by `uv` (system Python 3.15 is too new for torch wheels); PyTorch on
  **MPS** with CPU fallback; ultralytics (YOLO), supervision, `sports` (roboflow, git install), opencv-python,
  numpy, gradio, huggingface_hub (plus transformers/umap-learn/scikit-learn pulled in for TeamClassifier).
  Test runner: pytest. Fast tests: `uv run pytest`. Model tests (need downloaded weights): `uv run pytest -m slow`.
  `pytest` is configured with `addopts = -m "not slow"`, so slow tests only run when asked for.
  No dependencies beyond this list without asking.
- Layout:
  - `pipeline/__init__.py`: sets `PYTORCH_ENABLE_MPS_FALLBACK=1` before any torch import.
  - `pipeline/device.py`: `get_device() -> str` returns "mps" or "cpu" and logs a **loud warning** on CPU fallback.
  - `pipeline/types.py`: all shared dataclasses (below). `pipeline/pitch.py`: pitch geometry in metres.
  - `pipeline/detect.py`: YOLO wrappers (players/ball, pitch keypoints).
  - `pipeline/calibrate.py`: keypoints to validated, smoothed homography (stage 3).
  - `pipeline/project.py`: ground-point functions, image/pitch projection, receiver selection.
  - `pipeline/teams.py`: team split, goalkeeper assignment, attacking direction.
  - `pipeline/offside.py`: the law-faithful decision, pure functions only.
  - `pipeline/uncertainty.py`: Monte Carlo margin uncertainty, which drives TOO_CLOSE.
  - `pipeline/render.py`: calibration overlay, offside line on the frame, top-down view.
  - `pipeline/analyze.py`: `analyze_frame(...)` orchestration. `app.py`: Gradio UI.
  - `scripts/`: fetch_models.py, inspect_calibration.py, analyze.py (CLI), run_examples.py.
  - `eval/situations.json`: 5–6 demo situations. `models/`, `data/`, `out/` are gitignored.
  - `tests/`: one test file per module; synthetic data unless marked `@pytest.mark.slow`.
- Pitch frame (metres everywhere; convert to cm/px **only in render.py**): from
  `SoccerPitchConfiguration` (which is in cm) divided by 100. **T10 finding:** the library default (120x70 m, 20.15 m deep
  penalty area) is not to scale, so RANSAC rejected about half the real keypoints. `pitch.CONFIG` is therefore built with
  real markings on a 105x68 m pitch (penalty area 16.5x40.32, goal area 5.5x18.32, spot 11, circle 9.15). The vertex order is
  unchanged. On the samples, the least-squares residual is 2x lower than with the default. Pitch length varies by stadium
  (100–110 m), so points extrapolated far from the keypoints (e.g. the halfway line seen from a box view) can be 15–20 px off. Origin at a corner, x runs along the length
  `[0, PITCH_LENGTH_M]`, y runs along the width `[0, PITCH_WIDTH_M]`, and the goal lines are x=0 and
  x=PITCH_LENGTH_M. `pipeline/pitch.py` exports `PITCH_LENGTH_M`, `PITCH_WIDTH_M`, `VERTICES_M` (32,2) (same
  order as the keypoint model output), and `CONFIG` (the original SoccerPitchConfiguration).
- Models (T1, fetched by `scripts/fetch_models.py` into `models/`): `yolo-football-player-detection.pt`
  (YOLO11m detect; names `{0:'ball',1:'goalkeeper',2:'player',3:'referee'}`) and `yolo-football-pitch-detection.pt`
  (YOLO pose, single class `football_pitch`, kpt_shape [32,3]; keypoint i ↔ `VERTICES_M[i]`, i.e.
  SoccerPitchConfiguration vertex order, whose labels run 01..13,15..18,20..32,14,19). Use `result.keypoints.xy[0]`
  and `.conf[0]`. Sample frames: `data/samples/sample_0{0..5}.jpg` (1920x1080, pitch dataset test split).
  Pytest has `pythonpath=["."]`.
- Homography convention: fit **pitch→image** (`H_p2i`) with `cv2.findHomography(pitch_pts, img_pts, cv2.RANSAC,
  RANSAC_THRESH_PX)` so the RANSAC threshold and reprojection error are in pixels. `H_i2p = inv(H_p2i)`. Both are
  normalised so `H[2,2] == 1`. Projection uses `cv2.perspectiveTransform`. Deliberate deviation:
  `sports.common.view.ViewTransformer` is **not** used because it refits internally without RANSAC and hides
  the matrix. We need the matrix as a first-class value for validation, smoothing and perturbation.
- Key interfaces (`pipeline/types.py`):
  ```python
  @dataclass(frozen=True)
  class FrameDetections:          # stage 1
      boxes: np.ndarray           # (N,4) float xyxy, pixels
      classes: tuple[str, ...]    # each in {"player","goalkeeper","referee","ball"}
      confidences: np.ndarray     # (N,)
  @dataclass(frozen=True)
  class Keypoints:                # injectable/perturbable; index i <-> VERTICES_M[i]
      xy: np.ndarray              # (32,2) pixels
      conf: np.ndarray            # (32,)
  class CalibStatus(str, Enum): OK="ok"; REUSED="reused_last_good"; FAILED="failed"
  @dataclass(frozen=True)
  class Calibration:              # stage 3 output, first-class (never hidden in render)
      H_p2i: np.ndarray | None; H_i2p: np.ndarray | None
      status: CalibStatus
      flags: tuple[str, ...]      # subset of: few_points, near_collinear, clustered, ill_conditioned,
                                  # high_reproj, line_mismatch, cut, smoothed
      keypoints: Keypoints        # the input that produced this calibration
      inlier_mask: np.ndarray     # (32,) bool
      reproj_error_px: float      # mean over inliers; nan if none
  class Verdict(str, Enum): OFFSIDE; ONSIDE; TOO_CLOSE; NOT_APPLICABLE; UNDECIDABLE
  @dataclass(frozen=True)
  class OffsideDecision:
      verdict: Verdict
      offside_line_x_m: float | None    # governing line (stricter of ball line and defender line)
      defender_line_x_m: float | None
      ball_line_x_m: float | None
      second_last_defender_idx: int | None   # index into the defenders_xy passed in
      margin_m: float | None            # attacker depth minus governing depth; >0 means beyond the line
      reasons: tuple[str, ...]
  @dataclass(frozen=True)
  class MarginEstimate: mean_m: float; std_m: float; n_valid: int
  ```
- Ground point is swappable: `project.GROUND_POINTS = {"bottom_center": fn, "centroid": fn}`, where each
  `fn(boxes (N,4)) -> (N,2)`. Default is `"bottom_center"`, and every pipeline entry point takes
  `ground_point: str = "bottom_center"`.
- Calibration constants (module-level in calibrate.py; tuned in T10 on the 6 samples):
  `KP_CONF_THRESHOLD=0.5, MIN_POINTS=4, RANSAC_THRESH_PX=10.0 (5 px kept only ~55% of keypoints; 10 px keeps ~80% at
  ~2.8 px reproj), MIN_SPREAD_RATIO=0.05, MIN_HULL_AREA_FRAC=0.01,
  MAX_NORM_COND=1e7, MAX_REPROJ_PX=8.0, HIST_CORR_CUT=0.5, REPROJ_SPIKE_FACTOR=3.0, REPROJ_SPIKE_MIN_PX=10.0,
  SMOOTH_ALPHA=0.6`.
- Detectors (T10, settled): `PlayerDetector().detect(frame) -> FrameDetections` (conf 0.3, imgsz 1280) and
  `PitchKeypointDetector().detect(frame) -> Keypoints` (most confident pitch instance, raw keypoint conf, all-zero conf when no
  pitch is found). Both take about 90 ms per frame on MPS. `scripts/inspect_calibration.py [frames|--video clip --every N]`
  writes overlays to out/calibration/ and prints the metric behind each threshold.
- Calibrator (T8, settled): `_fit_and_check` runs select → few_points → geometry flags → RANSAC fit → ill_conditioned
  (normalized cond) → high_reproj, and any flag means the fit failed. `calibrate_single(frame, kps)` returns OK/FAILED only
  (no smoothing, so it suits the kick frame and the T15 perturbations). `Calibrator.calibrate` checks for a cut on every frame;
  a cut resets the smoother, the last-good H and the reproj history. OK frames are EMA-smoothed (flag `smoothed` when history
  was blended in) and reproj is recomputed for the smoothed H on the inliers. A failed fit gives REUSED with the last good H,
  or FAILED if there is none or a cut happened. Note that the EMA lags the camera during pans (alpha 0.6 → 60% of a step), so
  T16 should use `calibrate_single` on the kick frame unless smoothing is shown to help.
- Teams (T13, settled): `split_by_colour(frame, det)` (2-means on shirt Lab colour, per frame) is the default. On the
  samples it gave clean 10/10 splits. `TeamSplitter` (sports' SigLIP+UMAP+KMeans, fitted per clip, which means per match:
  fitting across matches clusters by match) agrees 90–95% within one match and is kept as an option. Both return 0/1 for
  "player" and `NO_TEAM=-1` for everything else; keepers are assigned later from pitch positions.
- analyze_frame (T16, settled): `analyze_frame(frame, click_xy, *, direction="auto"|+1|-1, restart, ground_point,
  keypoints=None, detections=None, detectors=None, team_ids=None, n_samples=None) -> AnalysisResult` (decision,
  calibration, detections, pitch_xy, team_ids, receiver_idx, defender_idx, attack_dir, direction_basis, margin, tolerance_m,
  frame_image, calibration_image, topdown_image). The receiver is the nearest "player"-class box. Defenders are the players
  and keepers of the other team. `second_last_defender_idx` is rewritten to index into detections. CLI: `scripts/analyze.py`.
- Line check (T22, settled): `line_distance(frame, H_p2i)` is the median distance from projected pitch edges (on the grass
  mask) to painted-line pixels (white top-hat inside the grass), in thousandths of the image width. Above
  `MAX_LINE_DIST=9` the result is `line_mismatch` and FAILED; with fewer than 50 samples on the grass it returns nan and the
  check is skipped. Samples score 1.0–5.5 and the wrong auto calibrations on the user clips 13–32.
  `calibrate_single(..., check_lines=False)` is used by the Monte Carlo resamples. Pitch vertices 10/11/18/19 sit at the
  penalty-arc intersections (as the dataset labels them; held-out residual 15–40 px → 3–8 px).
- Pitch landmarks (2026-12-10, settled): default source is PnLCalib (`pipeline/pnlcalib.py`, `PnLCalibDetector.detect(frame)
  -> Keypoints`). Two HRNetv2 models trained on SoccerNet-Calibration (+WC14/TSWC) solve a full camera, and our 32
  landmarks are projected through its ground-plane homography (kept if in front of the camera and within 25% of the frame
  outside it). About 0.25 s per frame on MPS. Fallback is the YOLO pitch model when the weights are missing, or
  OFFSIDE_PITCH_MODEL=yolo. Licences: PnLCalib code (vendored inference subset in `third_party/pnlcalib`) is GPL-2.0-or-later,
  compatible with this AGPL project; weights `models/pnlcalib/SV_kp`, `SV_lines` (~265 MB each) are CC BY 4.0, so cite
  Gutiérrez-Pérez & Agudo (CVPR 2024 / arXiv 2404.08401). Adds dependency `shapely`. On the user's clips it calibrates 4/6
  frames automatically (old model: 0/6). Clip 4 is correct but the line check cannot confirm it (faint lines), so the app
  has a "✔ landmarks look right" confirm button. Clips 2 (teal pitch) and 3 still need manual landmarks.
- Offside rules (offside.py, `decide_offside(attacker_xy, ball_xy | None, defenders_xy (M,2), attack_dir: int,
  pitch_length: float, restart: str = "open_play", tolerance_m: float = 0.0) -> OffsideDecision`):
  1. `depth(x) = x if attack_dir == +1 else pitch_length - x` (larger = nearer the opponents' goal line).
  2. restart in {"goal_kick","throw_in","corner_kick"} → NOT_APPLICABLE.
  3. M < 2 → UNDECIDABLE ("second-last opponent not visible").
  4. attacker depth <= pitch_length/2 → ONSIDE ("not in opponents' half"; being level with halfway counts as own half).
  5. Second-last opponent = 2nd-largest depth among **all** defenders, goalkeeper included. Do not assume the
     keeper is deepest.
  6. Ball line = ball depth. If ball_xy is None, use the defender line only and add reason "ball_not_detected".
  7. governing depth = max(defender depth, ball depth); margin = attacker depth − governing depth.
  8. If tolerance_m > 0 and |margin| <= tolerance_m → TOO_CLOSE. Else if margin > 0 → OFFSIDE. Else ONSIDE
     (level = onside).
  Line x values are converted back from depth to pitch x.
- Uncertainty band: `tolerance_m = max(2 * std_m, BAND_FLOOR_M)`, where std_m comes from Monte Carlo over
  keypoint pixel noise and bbox jitter (T15). Settled interface: `estimate_margin(frame, keypoints, attacker_box (4,),
  defender_boxes (M,4), ball_box | None, attack_dir, pitch_length, *, ground_point, kp_sigma_px=2.0, box_sigma_px=2.0,
  n_samples=200, seed=0) -> MarginEstimate` (calibrate_single per sample, ball uses the same ground point) and
  `tolerance_from(est)` (inf when there are fewer than 2 valid samples, which must not produce a confident verdict).
  BAND_FLOOR_M=0.10. The sigmas are provisional, so check them against real keypoint jitter in T18. On a synthetic view
  the std is about 6 cm near the keypoints and about 9 cm at 30 m of extrapolation.
- Conventions: small focused diffs; no reformatting outside the task; numpy arrays, not lists, across module
  boundaries; failures are **returned as status/flags**, never swallowed; nothing in pipeline/ prints (use
  `logging`). AGPL-3.0 applies via the Ultralytics weights and `sports` is MIT; both go in the README.

## Tasks
| ID | Title | Goal | Files | Depends on | Test command | Owner | Status |
|----|-------|------|-------|------------|--------------|-------|--------|
| T1 | Scaffold + env + models | uv project (py3.12), deps, pytest config with slow marker, pipeline/__init__.py, device.py, types.py, pitch.py, .gitignore, scripts/fetch_models.py (pulls the 2 martinjolif models and a few sample frames), MPS verified with a smoke inference; record weight filenames, class names and keypoint order in Architecture notes | pyproject.toml, .gitignore, pipeline/__init__.py, pipeline/device.py, pipeline/types.py, pipeline/pitch.py, scripts/fetch_models.py, tests/test_smoke.py | - | `uv run pytest` | claude | done |
| T2 | Ground points + projection | project.py: bottom_center, centroid, GROUND_POINTS registry, `image_to_pitch(H_i2p, pts)`, `pitch_to_image(H_p2i, pts)`, `select_player(boxes, click_xy, max_dist_px=50) -> int or None` (smallest box containing the click, else nearest bottom-center within max_dist_px) | pipeline/project.py, tests/test_project.py | T1 | `uv run pytest tests/test_project.py` | worker | done |
| T3 | Keypoint selection | calibrate.py: `select_correspondences(kps, conf_thr=KP_CONF_THRESHOLD) -> (img_pts, pitch_pts, mask)` plus `has_min_points(mask)`; synthetic tests for threshold edges and the <4 case | pipeline/calibrate.py, tests/test_calibrate_select.py | T1 | `uv run pytest tests/test_calibrate_select.py` | worker | done |
| T4 | RANSAC fit + reprojection | calibrate.py: `fit_homography(img_pts, pitch_pts) -> (H_p2i, H_i2p, inlier_mask, reproj_px)` using the convention in the notes; tests: recover a known synthetic H, reject injected outliers, reproj near 0 on clean data | pipeline/calibrate.py, tests/test_calibrate_fit.py | T3 | `uv run pytest tests/test_calibrate_fit.py` | worker | done |
| T5 | Degeneracy checks | calibrate.py: `check_point_geometry(img_pts, image_shape) -> tuple[str,...]` (near_collinear: singular-value ratio s2/s1 of centred points < MIN_SPREAD_RATIO; clustered: convex hull area / image area < MIN_HULL_AREA_FRAC) and `normalized_condition(H_p2i, img_pts, pitch_pts) -> float` (Hartley-normalise both point sets, cond of T_img @ H @ inv(T_pitch)); tests with collinear, clustered and well-spread sets | pipeline/calibrate.py, tests/test_calibrate_geometry.py | T4 | `uv run pytest tests/test_calibrate_geometry.py` | worker | done |
| T6 | Camera-cut detection | calibrate.py: `hist_correlation(prev_frame, frame)` (HSV H+S hist, cv2.HISTCMP_CORREL) and `is_cut(prev_frame, frame, prev_H_p2i, img_pts, pitch_pts, recent_reproj_median) -> bool` (corr < HIST_CORR_CUT, or reproj of prev H on current points > max(REPROJ_SPIKE_FACTOR*median, REPROJ_SPIKE_MIN_PX)); synthetic frame tests | pipeline/calibrate.py, tests/test_calibrate_cut.py | T4 | `uv run pytest tests/test_calibrate_cut.py` | worker | done |
| T7 | Temporal smoothing | calibrate.py: `HomographySmoother(alpha=SMOOTH_ALPHA)` with `.update(H_p2i) -> H_p2i` and `.reset()`; smooths the image positions of a fixed 5x3 grid of pitch points by EMA, then refits H from the grid; tests: constant H passes through unchanged, a step converges, reset drops history | pipeline/calibrate.py, tests/test_calibrate_smooth.py | T4 | `uv run pytest tests/test_calibrate_smooth.py` | worker | done |
| T8 | Calibrator orchestrator | Stateful `Calibrator.calibrate(frame, keypoints) -> Calibration`: select → min-points → fit → geometry/cond/reproj checks → cut → smoothing (reset on cut, never across one); on failure reuse last good H with status REUSED and flags, or FAILED with no history; also stateless `calibrate_single(frame, keypoints)` for single-frame and perturbation use. Synthetic sequence tests covering every flag | pipeline/calibrate.py, tests/test_calibrator.py | T5, T6, T7 | `uv run pytest tests/test_calibrator.py` | claude | done |
| T9 | Calibration overlay | render.py: `draw_calibration_overlay(frame, calib) -> image` projects all pitch edges (CONFIG.edges) through H_p2i and draws a status banner (green OK, amber REUSED, red FAILED) listing the flags and reproj px. Lets a bad homography be seen at once | pipeline/render.py, tests/test_render_overlay.py | T2, T8 | `uv run pytest tests/test_render_overlay.py` | worker | done |
| T10 | Model wrappers + visual check | detect.py: `PlayerDetector.detect(frame) -> FrameDetections`, `PitchKeypointDetector.detect(frame) -> Keypoints` on get_device(); scripts/inspect_calibration.py writes overlays for sample frames to out/; tune calibration constants on the samples | pipeline/detect.py, scripts/inspect_calibration.py, tests/test_detect.py | T1, T9 | `uv run pytest -m slow tests/test_detect.py` | claude | done |
| T11 | Offside law logic | offside.py `decide_offside` exactly per the rules in the notes; exhaustive synthetic tests: both attack directions, keeper not deepest, ball line stricter than defender line, level = onside, own half, halfway line, restarts, M<2, missing ball, tolerance band | pipeline/offside.py, tests/test_offside.py | T1 | `uv run pytest tests/test_offside.py` | worker | done |
| T12 | GK + attack direction (pure) | teams.py: `assign_goalkeepers(gk_xy, outfield_xy, outfield_team) -> (G,) team ids` (nearest team centroid) and `infer_attack_direction(def_outfield_xy, def_gk_xy or None, pitch_length) -> (dir:int, basis:str)` (defending GK side if present, else defending team mean x); synthetic tests | pipeline/teams.py, tests/test_teams.py | T1 | `uv run pytest tests/test_teams.py` | worker | done |
| T13 | Team classification | teams.py: wrap sports TeamClassifier (fit on player crops sampled across the clip, MPS for SigLIP, CPU for UMAP/KMeans), `split_teams(frame, detections) -> team ids`; referees excluded | pipeline/teams.py, tests/test_teams_classifier.py | T10, T12 | `uv run pytest -m slow tests/test_teams_classifier.py` | claude | done |
| T14 | Offside renderings | render.py: `draw_offside_line(frame, H_p2i, line_x_m, color)` (points (x,0) and (x,W) through H_p2i, clipped to the image) and `render_topdown(xy_m, team_ids, ball_m, line_x_m, highlight_idx)` via sports.annotators.soccer (m→cm here only); tests on a synthetic H | pipeline/render.py, tests/test_render_offside.py | T2 | `uv run pytest tests/test_render_offside.py` | worker | done |
| T15 | Uncertainty band | uncertainty.py: Monte Carlo over keypoint pixel noise and bbox jitter (calibrate_single on perturbed Keypoints, re-project attacker/defender/ball) → MarginEstimate; choose sigma defaults and BAND_FLOOR_M; tests that std grows with noise and with distance from keypoints | pipeline/uncertainty.py, tests/test_uncertainty.py | T8, T11 | `uv run pytest tests/test_uncertainty.py` | claude | done |
| T16 | analyze_frame + CLI | analyze.py: `analyze_frame(frame, click_xy, *, direction="auto", restart="open_play", ground_point="bottom_center", keypoints=None) -> AnalysisResult` (calibration, detections, pitch positions, teams, direction, decision, margin, both images); scripts/analyze.py CLI | pipeline/analyze.py, scripts/analyze.py, tests/test_analyze.py | T13, T14, T15 | `uv run pytest -m slow tests/test_analyze.py` | claude | done |
| T17 | Gradio app | app.py: upload clip → frame slider → click receiver → verdict + frame overlay + top-down + diagnostics (calib status/flags, reproj px, margin ± band); direction override and restart dropdown | app.py | T16 | `uv run pytest` | claude | done |
| T18 | Demo situations | You supply 5–6 public clips; build eval/situations.json (clip, kick frame, receiver click, expected call) and scripts/run_examples.py, which runs them and reports agreement | eval/situations.json, scripts/run_examples.py | T16, T21, T22 | `uv run python scripts/run_examples.py` | claude | in-progress |
| T19 | README | Pipeline, homography approach and failure modes, uncertainty band, semi-automation as a design choice, limitations, licensing (AGPL/MIT), how to run | README.md | T17, T18 | `uv run pytest` | claude | done |
| T20 | Landmark names + manual keypoints | landmarks.py: `LANDMARK_NAMES` (32 readable names in VERTICES_M order), `landmark_diagram() -> BGR image` (top-down pitch with each vertex numbered), `with_manual_points(base: Keypoints or None, points: dict[int, (x,y)], removed: set[int]) -> Keypoints` (manual conf 1.0, removed conf 0, else base or conf 0) | pipeline/landmarks.py, tests/test_landmarks.py | T14 | `uv run pytest tests/test_landmarks.py` | worker | done |
| T21 | Manual calibration in the app | App: auto keypoints are pre-filled and drawn numbered on the kick frame. A "calibrate" mode with a landmark dropdown lets the user click to place or move a landmark and delete wrong ones. Analysis uses the edited keypoints. Manual points use a click-noise sigma in the uncertainty band. Annotation line records the manual points | app.py, pipeline/uncertainty.py | T17, T20 | `uv run pytest` | claude | done |
| T22 | Line-marking check | calibrate.py: project the pitch edges through H, sample points along them, and measure the fraction that lands on white line pixels (HSV mask + tolerance). Below a threshold, add flag `line_mismatch` and treat the fit as failed. A "consistent but wrong" auto calibration (as on all 6 user clips) must be reported, not shown as OK | pipeline/calibrate.py, tests/test_calibrate_lines.py | T8 | `uv run pytest tests/test_calibrate_lines.py` | claude | done |
| T23 | Robust attack direction | Auto direction fails when the detector labels two goalkeepers in one box: both go to the same team, so both teams "attack" the same way. Make it consistent (the two teams attack opposite ways; at most one keeper per team when in different halves; prefer the keeper nearest a goal line) and show the basis in the UI | pipeline/teams.py, pipeline/analyze.py, tests/test_teams.py | T16 | `uv run pytest tests/test_teams.py` | claude | todo |

Status values: todo / in-progress / done / blocked

## Log
- 2026-12-09 plan created
- 2026-12-09 T1 done (claude): uv py3.12 env, core types/pitch/device, models + 6 samples fetched, MPS smoke inference passes
- 2026-12-09 T2 done (worker): project.py ground points, perspectiveTransform projection, select_player; 15 tests
- 2026-12-09 T3 done (worker): calibrate.py constants, select_correspondences, has_min_points; 8 tests
- 2026-12-09 T4 done (worker): fit_homography (RANSAC p2i, normalised, inliers, reproj px); 6 tests
- 2026-12-09 T5 done (worker): check_point_geometry (near_collinear/clustered), Hartley normalized_condition; 10 tests
- 2026-12-09 T6 done (worker): hist_correlation, is_cut (hist corr or prev-H reproj spike); 13 tests
- 2026-12-09 T7 done (worker): HomographySmoother EMA on 5x3 grid + LS refit; claude removed worker's unneeded Gauss-Newton polish; 8 tests
- 2026-12-09 T8 done (claude): Calibrator + calibrate_single, cut-safe reuse, 15 synthetic sequence tests covering every flag
- 2026-12-09 T11 done (worker): decide_offside per rules 1-8 (ball line, GK-agnostic 2nd-last, tolerance band); 23 tests
- 2026-12-09 T15 done (claude): Monte Carlo estimate_margin + tolerance_from; 9 tests (noise, extrapolation distance, failures)
- 2026-12-09 T12 done (worker): assign_goalkeepers (nearest centroid; weak when both teams crowd one box, the UI direction override covers it), infer_attack_direction; 13 tests
- 2026-12-10 T14 done (worker): draw_offside_line (clipped), render_topdown via sports annotators (m->cm here only); 6 tests
- 2026-12-10 T9 done (worker): draw_calibration_overlay: magenta pitch edges, inlier/outlier keypoints, status banner; 6 tests
- 2026-12-10 T10 done (claude): detectors + inspect script; fixed pitch geometry to real 105x68 markings (library default not to scale); RANSAC 5→10 px, KP_SIGMA_PX 2→3; all 6 samples OK at 1.3–4.6 px
- 2026-12-10 T13 done (claude): split_by_colour default + TeamSplitter (SigLIP, per clip); slow test fits on one match
- 2026-12-10 T16 done (claude): analyze_frame + CLI; ~0.2 s per analysis on MPS (200 MC samples); 5 slow tests
- 2026-12-10 T17 done (claude): Gradio app (clip/still, frame slider, click receiver, verdict + overlays + diagnostics, annotation line); colour team split by default
- 2026-12-10 finding: pitch keypoint model does not generalize to the user's 6 clips (other leagues, 360–480p): it confuses the penalty arc with the centre circle and the goal area with the penalty area, giving consistent-but-wrong homographies (reproj 2–3 px, status ok). Added T20–T22 (manual calibration + line check) before T18; T23 for the direction heuristic
- 2026-12-10 T22 done (claude): line_mismatch check; all 6 user-clip auto calibrations now FAILED (were wrongly OK); samples stay OK
- 2026-12-10 pitch: vertices 10/11/18/19 moved to the penalty-arc intersections (inliers 78%→92% on samples)
- 2026-12-10 T20 done (worker): landmarks.py: LANDMARK_NAMES, landmark_label, landmark_diagram, with_manual_points; 16 tests
- 2026-12-10 T21 done (claude): app calibration step: auto keypoints are checked by the line test; when they fail, the user places landmarks (dropdown + click, remove, ignore all auto, reset). The annotation line records the landmarks used. On clip 5, 8 clicked landmarks give 1.2 px reproj and line distance 2.1. The keypoint noise sigma stays 3 px (conservative for clicks)
- 2026-12-10 T21 follow-up (claude): draggable landmark editor (gr.HTML + JS: drag, shift-drag all, click to place, double-click to remove, arrow nudge, live in-browser homography). RANSAC-rejected handles come back red and are named in the status. Fixed a slider-reset crash, turned off Gradio/HF telemetry, and scaled the verdict banner. Verified end to end in headless Chromium (load, clear, place 8, drag, receiver click)
- 2026-12-10 editor: zoom-out slider (0–150% around the frame) so off-screen landmarks can be placed by extending visible lines. It auto-zooms so no handle is hidden, and handle size follows the zoom. In the uncertainty band, off-frame landmarks get 3x keypoint sigma (OFF_FRAME_SIGMA_FACTOR). Browser-verified: clip 5 near corner flag at (962,414) on a 640 px frame gives 9/9 landmarks, 1.0 px
- 2026-12-10 decisions (claude), from 4 user annotations: (1) user-edited landmarks make the line check advisory (it falsely failed 3/4 correct manual calibrations on faint or teal pitches); (2) direction is chosen relative to the screen ('attackers play towards the right/left of the screen'), converted with the calibration (fixes the +1/x=105 confusion when the landmarks are on the left goal); (3) ball detections on painted spots are ignored (clip 4: the penalty spot was the 'ball'); (4) agnostic NMS removes referee-as-player duplicates; (5) colour split: a small third colour group far from both teams becomes NO_TEAM (keeper or referee), and any such player inside the defended penalty area is the keeper; (6) a keeper out of view (defended goal off-frame, no candidate in the box) is assumed on the goal line; (7) body-extent noise 0.2 m per player in the MC; (8) the UI shows P(offside) for too-close calls. eval: clip 3, 4 ✓; clip 1 too close (P offside 86%) vs offside; clip 2 too close vs onside, direction to confirm
- 2026-12-10 PnLCalib integrated as default landmark source (auto calibration 0/6 → 4/6 user clips); confirm button; fetch script downloads its weights
- 2026-12-10 second-last defender (claude): the result image shows every player's team as a dot at the feet (same colours as top-down). App step 3 '(optional) click the second-last defender' overrides the automatic choice: analyze_frame(defender_xy=...) uses that player plus an assumed deeper keeper, and the ball line + uncertainty band still apply; reason 'second-last defender chosen by the user'. A 'use the automatic second-last defender' button reverts. The annotation and run_examples carry defender_click. Browser-verified on clip 4 (auto: too close, leaning offside 90%; user-picked other defender: offside +3.02 m)
- 2026-12-10 T19 done (claude): README (pipeline, homography + failure modes, PnLCalib vs the first keypoint model 1/6→4/6, uncertainty band, semi-automation, limits, how to run, credits/licences incl. the PnLCalib citation); figures in docs/figures come from CC BY 4.0 sample frames only. The presentation deck (private claude.ai artifact) uses the user's clips
