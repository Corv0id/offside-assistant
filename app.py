"""Gradio demo: upload a clip (or a still), pick the kick frame, check/fix the calibration, click the receiver.

    uv run python app.py        # http://127.0.0.1:7860
"""

import logging
from functools import lru_cache

import cv2
import gradio as gr
import numpy as np

from pipeline.analyze import AnalysisResult, Detectors, analyze_frame
from pipeline.calibrate import KP_CONF_THRESHOLD, calibrate_single
from pipeline.landmarks import LANDMARK_NAMES, landmark_diagram, landmark_label, with_manual_points
from pipeline.project import GROUND_POINTS
from pipeline.render import draw_calibration_overlay
from pipeline.types import CalibStatus, Keypoints


DIRECTIONS = {
    "auto (from the defending keeper / team)": "auto",
    "attack towards the right goal (x = 105)": 1,
    "attack towards the left goal (x = 0)": -1,
}
RESTARTS = ["open_play", "goal_kick", "throw_in", "corner_kick"]
MODE_CALIBRATE = "1 · place pitch landmarks"
MODE_RECEIVER = "2 · click the receiver"
LANDMARK_CHOICES = [landmark_label(i) for i in range(len(LANDMARK_NAMES))]
MANUAL_BGR = (255, 0, 255)
AUTO_BGR = (0, 255, 255)


@lru_cache(maxsize=1)
def detectors() -> Detectors:
    return Detectors()


def video_info(path: str) -> tuple[int, float]:
    cap = cv2.VideoCapture(path)
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()
    return n, fps


def read_frame(path: str, index: int) -> np.ndarray | None:
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def to_rgb(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_frame(frame):
    """New kick frame: detect auto keypoints, clear manual edits, show the calibration to check."""
    if frame is None:
        return None, None, None, {}, [], "", gr.update()
    auto = detectors().pitch.detect(frame)
    image, status = calibration_view(frame, auto, {}, [])
    mode = MODE_RECEIVER if status.startswith("✅") else MODE_CALIBRATE
    return image, frame, auto, {}, [], status, gr.update(value=mode)


def on_video(path):
    if not path:
        return (gr.update(maximum=0, value=0, visible=False), *load_frame(None))
    n, fps = video_info(path)
    slider = gr.update(minimum=0, maximum=max(n - 1, 0), value=0, step=1, visible=True, label=f"kick frame ({fps:.0f} fps)")
    return (slider, *load_frame(read_frame(path, 0)))


def on_slider(path, index):
    return load_frame(read_frame(path, index) if path else None)


def on_still(image):
    return load_frame(None if image is None else cv2.cvtColor(image, cv2.COLOR_RGB2BGR))


def current_keypoints(auto: Keypoints | None, manual: dict, removed: list) -> Keypoints:
    points = {int(i): tuple(xy) for i, xy in manual.items()}
    return with_manual_points(auto, points, set(int(i) for i in removed))


def calibration_view(frame, auto, manual, removed) -> tuple[np.ndarray, str]:
    """Calibration overlay with every used landmark numbered (magenta = placed by you, yellow = auto)."""
    kps = current_keypoints(auto, manual, removed)
    calib = calibrate_single(frame, kps)
    image = draw_calibration_overlay(frame, calib)
    scale = max(0.4, frame.shape[1] / 1600)
    for i in np.flatnonzero(kps.conf >= KP_CONF_THRESHOLD):
        x, y = kps.xy[i].round().astype(int)
        colour = MANUAL_BGR if str(i) in {str(k) for k in manual} else AUTO_BGR
        cv2.circle(image, (int(x), int(y)), max(3, int(4 * scale)), colour, -1)
        cv2.putText(image, str(i), (int(x) + 6, int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 2)
    if calib.status is CalibStatus.OK:
        status = (f"✅ Calibration OK ({calib.reproj_error_px:.1f} px). Check that the magenta lines sit on the "
                  f"painted lines, then switch to *{MODE_RECEIVER}*.")
    else:
        status = (f"⚠️ Calibration failed ({', '.join(calib.flags)}). Fix it in *{MODE_CALIBRATE}*: choose a landmark, "
                  f"click where it is in the frame; remove wrong ones, or ignore all auto landmarks and place at "
                  f"least 4 spread-out ones yourself.")
    return to_rgb(image), status


def on_landmark_edit(action, frame, auto, manual, removed, landmark):
    if frame is None:
        raise gr.Error("Load a clip or an image first.")
    manual, removed = dict(manual), list(removed)
    i = LANDMARK_CHOICES.index(landmark)
    if action == "remove":
        manual.pop(str(i), None)
        removed = sorted(set(removed) | {i})
    elif action == "ignore_auto":
        removed = list(range(len(LANDMARK_NAMES)))
    elif action == "reset":
        manual, removed = {}, []
    image, status = calibration_view(frame, auto, manual, removed)
    return image, manual, removed, status


def diagnostics(r: AnalysisResult) -> str:
    d, c = r.decision, r.calibration
    lines = [f"### {d.verdict.value.replace('_', ' ').upper()}"]
    if d.margin_m is not None:
        lines.append(f"**Margin** {d.margin_m:+.2f} m (positive = beyond the line); "
                     f"too-close band ±{r.tolerance_m:.2f} m")
    if r.margin is not None and r.margin.n_valid:
        lines.append(f"**Monte Carlo** mean {r.margin.mean_m:+.2f} m, std {r.margin.std_m:.3f} m "
                     f"({r.margin.n_valid} samples)")
    if d.offside_line_x_m is not None:
        ball = "n/a" if d.ball_line_x_m is None else f"{d.ball_line_x_m:.2f} m"
        lines.append(f"**Lines** governing x = {d.offside_line_x_m:.2f} m · second-last defender "
                     f"{d.defender_line_x_m:.2f} m · ball {ball}")
    if r.attack_dir is not None:
        lines.append(f"**Attack direction** {'→ x = 105' if r.attack_dir == 1 else '← x = 0'} ({r.direction_basis})")
    lines.append(f"**Calibration** {c.status.value} · reproj {c.reproj_error_px:.2f} px · "
                 f"inliers {int(c.inlier_mask.sum())} · flags: {', '.join(c.flags) or 'none'}")
    if d.reasons:
        lines.append(f"**Notes** {'; '.join(d.reasons)}")
    return "\n\n".join(lines)


def annotation(path, index, click, direction, restart, kps: Keypoints) -> str:
    """One situation for eval/situations.json: everything needed to reproduce this analysis without the UI."""
    import json
    from pathlib import Path

    used = {int(i): [round(float(v), 1) for v in kps.xy[i]] for i in np.flatnonzero(kps.conf >= KP_CONF_THRESHOLD)}
    item = {"clip": Path(path).name if path else None, "kick_frame": int(index or 0),
            "click": [int(click[0]), int(click[1])], "direction": DIRECTIONS[direction], "restart": restart,
            "landmarks": used, "expected": "?"}
    return f"\n\n**Annotation** `{json.dumps(item)}`"


def on_select(mode, frame, auto, manual, removed, landmark, path, index, direction, restart, ground_point,
              evt: gr.SelectData):
    if frame is None:
        raise gr.Error("Load a clip or an image first.")
    if mode == MODE_CALIBRATE:
        i = LANDMARK_CHOICES.index(landmark)
        manual = {**manual, str(i): [float(evt.index[0]), float(evt.index[1])]}
        removed = [r for r in removed if r != i]
        image, status = calibration_view(frame, auto, manual, removed)
        nxt = LANDMARK_CHOICES[(i + 1) % len(LANDMARK_CHOICES)]
        return image, manual, removed, status, gr.update(value=nxt), gr.update(), gr.update(), gr.update(), gr.update()
    kps = current_keypoints(auto, manual, removed)
    det = detectors().players.detect(frame)
    r = analyze_frame(frame, tuple(evt.index), direction=DIRECTIONS[direction], restart=restart,
                      ground_point=ground_point, keypoints=kps, detections=det, detectors=detectors())
    notes = diagnostics(r) + annotation(path, index, evt.index, direction, restart, kps)
    return (gr.update(), manual, removed, gr.update(), gr.update(), notes, to_rgb(r.frame_image),
            to_rgb(r.topdown_image), to_rgb(r.calibration_image))


def build() -> gr.Blocks:
    with gr.Blocks(title="Offside Assistant") as demo:
        gr.Markdown(
            "# Semi-automated offside assistant\n"
            "Upload a clip and move the slider to the frame where the ball is played. **Check the calibration**: the "
            "magenta lines must sit on the painted pitch lines; if not, place a few landmarks yourself. Then **click "
            "the receiver**. You choose the kick frame, the calibration and the receiver, as in semi-automated VAR; "
            "the tool finds the second-last defender and the ball and returns *too close to call* when the margin is "
            "inside this situation's measurement uncertainty."
        )
        frame_state, auto_state = gr.State(None), gr.State(None)
        manual_state, removed_state = gr.State({}), gr.State([])
        with gr.Row():
            with gr.Column(scale=1):
                video = gr.Video(label="clip", sources=["upload"])
                still = gr.Image(label="…or a still frame", type="numpy", sources=["upload"])
                slider = gr.Slider(label="kick frame", visible=False)
                mode = gr.Radio([MODE_CALIBRATE, MODE_RECEIVER], value=MODE_CALIBRATE, label="clicking on the frame will")
                with gr.Group():
                    landmark = gr.Dropdown(LANDMARK_CHOICES, value=LANDMARK_CHOICES[9], label="landmark to place")
                    with gr.Row():
                        remove_btn = gr.Button("remove this landmark", size="sm")
                        ignore_btn = gr.Button("ignore all auto landmarks", size="sm")
                        reset_btn = gr.Button("reset to auto", size="sm")
                with gr.Accordion("landmark numbers", open=False):
                    gr.Image(to_rgb(landmark_diagram()), show_label=False, interactive=False)
                direction = gr.Radio(list(DIRECTIONS), value=next(iter(DIRECTIONS)), label="attack direction")
                restart = gr.Dropdown(RESTARTS, value="open_play", label="restart")
                ground = gr.Dropdown(sorted(GROUND_POINTS), value="bottom_center", label="ground point")
            with gr.Column(scale=2):
                frame_view = gr.Image(label="kick frame", type="numpy", interactive=False)
                calib_status = gr.Markdown()
                verdict = gr.Markdown()
        with gr.Row():
            result_view = gr.Image(label="offside line", type="numpy", interactive=False)
            topdown_view = gr.Image(label="top-down", type="numpy", interactive=False)
        calib_view = gr.Image(label="calibration used (magenta = projected pitch lines)", type="numpy",
                              interactive=False)

        loaded = [frame_view, frame_state, auto_state, manual_state, removed_state, calib_status, mode]
        video.change(on_video, video, [slider, *loaded])
        slider.release(on_slider, [video, slider], loaded)
        still.upload(on_still, still, loaded)
        edit_in = [frame_state, auto_state, manual_state, removed_state, landmark]
        edit_out = [frame_view, manual_state, removed_state, calib_status]
        for btn, action in ((remove_btn, "remove"), (ignore_btn, "ignore_auto"), (reset_btn, "reset")):
            btn.click(lambda *a, act=action: on_landmark_edit(act, *a), edit_in, edit_out)
        frame_view.select(
            on_select,
            [mode, *edit_in, video, slider, direction, restart, ground],
            [frame_view, manual_state, removed_state, calib_status, landmark, verdict, result_view, topdown_view,
             calib_view],
        )
    return demo


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build().launch(server_name="127.0.0.1")
