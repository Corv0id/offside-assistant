"""Gradio demo: upload a clip (or a still), pick the kick frame, check/fix the calibration, click the receiver.

    uv run python app.py        # http://127.0.0.1:7860
"""

import json
import logging
import os
from functools import lru_cache
from pathlib import Path

import cv2

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # keep everything on localhost
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import gradio as gr  # noqa: E402
import numpy as np

import landmark_editor
from pipeline.analyze import AnalysisResult, Detectors, analyze_frame
from pipeline.calibrate import KP_CONF_THRESHOLD, MAX_LINE_DIST, calibrate_single, line_distance
from pipeline.landmarks import LANDMARK_NAMES, landmark_diagram, with_manual_points
from pipeline.project import GROUND_POINTS
from pipeline.render import draw_calibration_overlay
from pipeline.types import CalibStatus, Keypoints

DIRECTIONS = {
    "auto (from the defending keeper / team)": "auto",
    "attackers play towards the RIGHT of the screen": "screen_right",
    "attackers play towards the LEFT of the screen": "screen_left",
}
RESTARTS = ["open_play", "goal_kick", "throw_in", "corner_kick"]
MODE_CALIBRATE = "1 · adjust pitch landmarks"
MODE_RECEIVER = "2 · click the receiver"
MODE_DEFENDER = "3 · (optional) click the second-last defender"
ALL_LANDMARKS = list(range(len(LANDMARK_NAMES)))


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


# --- calibration state: auto keypoints + manual edits ------------------------------------------------------------
# manual: {"index": [x, y]} placed or moved by the user; removed: indices whose auto keypoint is ignored.
# Any edit in the editor freezes the whole handle set as manual (removed = all), so what you see is what is used.


def current_keypoints(auto: Keypoints | None, manual: dict, removed: list) -> Keypoints:
    points = {int(i): tuple(xy) for i, xy in manual.items()}
    return with_manual_points(auto, points, set(int(i) for i in removed))


def outliers(kps: Keypoints, calib) -> list[int]:
    """Landmarks in use that the RANSAC fit rejected (only meaningful once a homography was fitted)."""
    if calib.H_p2i is None:
        return []
    return [int(i) for i in np.flatnonzero((kps.conf >= KP_CONF_THRESHOLD) & ~calib.inlier_mask)]


def user_confirmed(manual: dict, removed: list) -> bool:
    """Landmarks edited by a person: the painted-line check only advises (faint lines, odd grass can fool it)."""
    return bool(manual) or bool(removed)


def calibration_status(frame: np.ndarray, kps: Keypoints, confirmed: bool = False) -> str:
    calib = calibrate_single(frame, kps, check_lines=not confirmed)
    n = int((kps.conf >= KP_CONF_THRESHOLD).sum())
    bad = outliers(kps, calib)
    note = ""
    if bad:
        names = ", ".join(str(i) for i in bad)
        note = (f" 🔴 Landmark{'s' if len(bad) > 1 else ''} {names} {'do' if len(bad) > 1 else 'does'} not fit the others "
                f"and {'are' if len(bad) > 1 else 'is'} ignored (red): move onto the intersection or double-click to remove.")
    if calib.status is CalibStatus.OK:
        lines = "lines match the paint"
        if confirmed:
            dist = line_distance(frame, calib.H_p2i)
            if not dist <= MAX_LINE_DIST:  # nan (cannot judge) or too far
                lines = ("the painted lines could not be confirmed automatically (faint lines or unusual grass): "
                         "check that the magenta lines sit on them")
        return (f"✅ Calibration OK: {n - len(bad)} of {n} landmarks used, {calib.reproj_error_px:.1f} px, {lines}. "
                f"Switch to *{MODE_RECEIVER}*.{note}")
    if calib.flags == ("line_mismatch",):
        return (f"⚠️ The automatic check could not match the pitch lines to the paint (faint lines or unusual grass "
                f"can cause this). If the magenta lines sit on the white lines, press **✔ landmarks look right**; "
                f"otherwise drag the handles onto the painted intersections.{note}")
    return (f"⚠️ Calibration failed ({', '.join(calib.flags)}) with {n} landmarks. Drag the handles onto the painted "
            f"intersections until the magenta lines sit on the white lines (at least 4, spread out).{note}")


def calibration_image(frame: np.ndarray, kps: Keypoints, confirmed: bool = False) -> np.ndarray:
    return to_rgb(draw_calibration_overlay(frame, calibrate_single(frame, kps, check_lines=not confirmed)))


def load_frame(frame):
    """New kick frame: detect auto keypoints, clear manual edits, show them in the editor."""
    if frame is None:
        return {}, None, None, None, {}, [], "", gr.update(), None, None
    auto = detectors().pitch.detect(frame)
    status = calibration_status(frame, auto)
    mode = MODE_RECEIVER if status.startswith("✅") else MODE_CALIBRATE
    return (landmark_editor.editor_value(frame, auto), calibration_image(frame, auto), frame, auto, {}, [], status,
            gr.update(value=mode), None, None)


def on_video(path):
    if not path:
        return (gr.update(visible=False), *load_frame(None))
    n, fps = video_info(path)
    slider = gr.update(minimum=0, maximum=max(n - 1, 0), value=0, step=1, visible=True, label=f"kick frame ({fps:.0f} fps)")
    return (slider, *load_frame(read_frame(path, 0)))


def on_slider(path, index):
    return load_frame(read_frame(path, index) if path else None)


def on_still(image):
    return load_frame(None if image is None else cv2.cvtColor(image, cv2.COLOR_RGB2BGR))


def on_editor_input(frame, auto, evt: gr.EventData):
    """Handles moved/added/removed in the browser: they become the landmarks used; rejected ones come back red."""
    if frame is None:
        return gr.update(), {}, [], ""
    manual = {str(i): [float(x), float(y)] for i, (x, y) in (getattr(evt, "points", None) or {}).items()}
    removed = ALL_LANDMARKS
    kps = current_keypoints(auto, manual, removed)
    editor = landmark_editor.editor_value(frame, kps, outliers(kps, calibrate_single(frame, kps)))
    return editor, manual, removed, calibration_status(frame, kps, confirmed=True)


def on_reset(frame, auto):
    """Back to the detector's landmarks."""
    if frame is None:
        return {}, {}, [], ""
    return landmark_editor.editor_value(frame, auto), {}, [], calibration_status(frame, auto)


def on_confirm(frame, auto, manual, removed):
    """The shown landmarks are right: freeze them as user-confirmed (the line check then only advises)."""
    if frame is None:
        return {}, {}, [], ""
    kps = current_keypoints(auto, manual, removed)
    manual = {str(i): [float(x), float(y)] for i, (x, y) in enumerate(kps.xy) if kps.conf[i] >= KP_CONF_THRESHOLD}
    kps = current_keypoints(auto, manual, ALL_LANDMARKS)
    editor = landmark_editor.editor_value(frame, kps, outliers(kps, calibrate_single(frame, kps, check_lines=False)))
    return editor, manual, ALL_LANDMARKS, calibration_status(frame, kps, confirmed=True)


def on_clear(frame, auto):
    """Drop every auto landmark and start placing from scratch."""
    if frame is None:
        return {}, {}, [], ""
    kps = current_keypoints(auto, {}, ALL_LANDMARKS)
    return landmark_editor.editor_value(frame, kps), {}, ALL_LANDMARKS, calibration_status(frame, kps, confirmed=True)


def on_mode(mode, frame, auto, manual, removed):
    """Show the editor while calibrating, and the (official) calibration overlay to click the receiver on."""
    receiver = mode in (MODE_RECEIVER, MODE_DEFENDER)
    confirmed = user_confirmed(manual, removed)
    image = (calibration_image(frame, current_keypoints(auto, manual, removed), confirmed)
             if frame is not None and receiver else None)
    return gr.update(visible=not receiver), gr.update(visible=receiver, value=image)


def diagnostics(r: AnalysisResult) -> str:
    d, c = r.decision, r.calibration
    heading = d.verdict.value.replace("_", " ").upper()
    if d.verdict.value == "too_close_to_call" and r.margin is not None and r.margin.n_valid:
        lean = "offside" if r.margin.p_beyond >= 0.5 else "onside"
        heading += f" (leaning {lean}: {max(r.margin.p_beyond, 1 - r.margin.p_beyond):.0%})"
    lines = [f"### {heading}"]
    if d.margin_m is not None:
        lines.append(f"**Margin** {d.margin_m:+.2f} m (positive = beyond the line); "
                     f"too-close band ±{r.tolerance_m:.2f} m")
    if r.margin is not None and r.margin.n_valid:
        lines.append(f"**Monte Carlo** mean {r.margin.mean_m:+.2f} m, std {r.margin.std_m:.3f} m "
                     f"({r.margin.n_valid} samples) · **beyond the line in {r.margin.p_beyond:.0%} of samples**")
    if d.offside_line_x_m is not None:
        ball = "n/a" if d.ball_line_x_m is None else f"{d.ball_line_x_m:.2f} m"
        lines.append(f"**Lines** governing x = {d.offside_line_x_m:.2f} m · second-last defender "
                     f"{d.defender_line_x_m:.2f} m · ball {ball}")
    if r.attack_dir is not None:
        lines.append(f"**Attack direction** pitch {'+x' if r.attack_dir == 1 else '−x'} ({r.direction_basis})")
    lines.append(f"**Calibration** {c.status.value} · reproj {c.reproj_error_px:.2f} px · "
                 f"inliers {int(c.inlier_mask.sum())} · flags: {', '.join(c.flags) or 'none'}")
    if d.reasons:
        lines.append(f"**Notes** {'; '.join(d.reasons)}")
    return "\n\n".join(lines)


def annotation(path, index, click, direction, restart, kps: Keypoints, defender_click=None) -> str:
    """One situation for eval/situations.json: everything needed to reproduce this analysis without the UI."""
    used = {int(i): [round(float(v), 1) for v in kps.xy[i]] for i in np.flatnonzero(kps.conf >= KP_CONF_THRESHOLD)}
    item = {"clip": Path(path).name if path else None, "kick_frame": int(index or 0),
            "click": [int(click[0]), int(click[1])], "direction": DIRECTIONS[direction], "restart": restart,
            "landmarks": used, "expected": "?"}
    if defender_click is not None:
        item["defender_click"] = [int(defender_click[0]), int(defender_click[1])]
    return f"\n\n**Annotation** `{json.dumps(item)}`"


def analyse(frame, auto, manual, removed, path, index, direction, restart, ground_point, receiver_click,
            defender_click):
    kps = current_keypoints(auto, manual, removed)
    det = detectors().players.detect(frame)
    r = analyze_frame(frame, tuple(receiver_click), direction=DIRECTIONS[direction], restart=restart,
                      ground_point=ground_point, keypoints=kps, detections=det, detectors=detectors(),
                      check_lines=not user_confirmed(manual, removed), defender_xy=defender_click)
    notes = diagnostics(r) + annotation(path, index, receiver_click, direction, restart, kps, defender_click)
    if defender_click is None and r.decision.second_last_defender_idx is not None:
        notes += (f"\n\nBlue box = second-last defender chosen automatically. If it is wrong, choose *{MODE_DEFENDER}* "
                  f"and click the right player.")
    return notes, to_rgb(r.frame_image), to_rgb(r.topdown_image), to_rgb(r.calibration_image)


def on_frame_click(mode, frame, auto, manual, removed, receiver_click, defender_click, path, index, direction, restart,
                   ground_point, evt: gr.SelectData):
    if frame is None:
        raise gr.Error("Load a clip or an image first.")
    click = [float(evt.index[0]), float(evt.index[1])]
    if mode == MODE_DEFENDER:
        if receiver_click is None:
            raise gr.Error(f"Click the receiver first ({MODE_RECEIVER}).")
        defender_click = click
    else:
        receiver_click, defender_click = click, None  # a new receiver starts from the automatic defender
    outputs = analyse(frame, auto, manual, removed, path, index, direction, restart, ground_point, receiver_click,
                      defender_click)
    return (*outputs, receiver_click, defender_click)


def on_auto_defender(frame, auto, manual, removed, receiver_click, path, index, direction, restart, ground_point):
    if frame is None or receiver_click is None:
        return gr.update(), gr.update(), gr.update(), gr.update(), None
    return (*analyse(frame, auto, manual, removed, path, index, direction, restart, ground_point, receiver_click,
                     None), None)


def build() -> gr.Blocks:
    with gr.Blocks(title="Offside Assistant", analytics_enabled=False) as demo:
        gr.Markdown(
            "# Semi-automated offside assistant\n"
            "Upload a clip and move the slider to the frame where the ball is played. **Check the calibration**: drag "
            "the landmark handles until the magenta lines sit on the painted lines. Then **click the receiver**. You "
            "choose the kick frame, the calibration and the receiver, as in semi-automated VAR; the tool finds the "
            "second-last defender and the ball and returns *too close to call* when the margin is inside this "
            "situation's measurement uncertainty."
        )
        frame_state, auto_state = gr.State(None), gr.State(None)
        manual_state, removed_state = gr.State({}), gr.State([])
        receiver_state, defender_state = gr.State(None), gr.State(None)
        with gr.Row():
            with gr.Column(scale=1):
                video = gr.Video(label="clip", sources=["upload"])
                still = gr.Image(label="…or a still frame", type="numpy", sources=["upload"])
                slider = gr.Slider(label="kick frame", visible=False)
                mode = gr.Radio([MODE_CALIBRATE, MODE_RECEIVER, MODE_DEFENDER], value=MODE_CALIBRATE, label="step")
                auto_defender_btn = gr.Button("use the automatic second-last defender", size="sm")
                confirm_btn = gr.Button("✔ landmarks look right", size="sm", variant="primary")
                with gr.Row():
                    reset_btn = gr.Button("reset to detected landmarks", size="sm")
                    clear_btn = gr.Button("clear all landmarks", size="sm")
                with gr.Accordion("landmark numbers", open=False):
                    gr.Image(to_rgb(landmark_diagram()), show_label=False, interactive=False)
                direction = gr.Radio(list(DIRECTIONS), value=next(iter(DIRECTIONS)), label="attack direction")
                restart = gr.Dropdown(RESTARTS, value="open_play", label="restart")
                ground = gr.Dropdown(sorted(GROUND_POINTS), value="bottom_center", label="ground point")
            with gr.Column(scale=2):
                editor = gr.HTML(value={}, html_template=landmark_editor.TEMPLATE, css_template=landmark_editor.CSS,
                                 js_on_load=landmark_editor.JS)
                frame_view = gr.Image(label="kick frame: click the receiver (step 2) or the second-last defender (step 3)",
                                      type="numpy", interactive=False,
                                      visible=False)
                calib_status = gr.Markdown()
                verdict = gr.Markdown()
        with gr.Row():
            result_view = gr.Image(label="offside line", type="numpy", interactive=False)
            topdown_view = gr.Image(label="top-down", type="numpy", interactive=False)
        calib_view = gr.Image(label="calibration used (magenta = projected pitch lines)", type="numpy",
                              interactive=False)

        loaded = [editor, frame_view, frame_state, auto_state, manual_state, removed_state, calib_status, mode,
                  receiver_state, defender_state]
        video.change(on_video, video, [slider, *loaded])
        slider.release(on_slider, [video, slider], loaded)
        still.upload(on_still, still, loaded)
        editor.input(on_editor_input, [frame_state, auto_state], [editor, manual_state, removed_state, calib_status])
        reset_btn.click(on_reset, [frame_state, auto_state], [editor, manual_state, removed_state, calib_status])
        clear_btn.click(on_clear, [frame_state, auto_state], [editor, manual_state, removed_state, calib_status])
        confirm_btn.click(on_confirm, [frame_state, auto_state, manual_state, removed_state],
                          [editor, manual_state, removed_state, calib_status])
        mode.change(on_mode, [mode, frame_state, auto_state, manual_state, removed_state], [editor, frame_view])
        results = [verdict, result_view, topdown_view, calib_view]
        frame_view.select(
            on_frame_click,
            [mode, frame_state, auto_state, manual_state, removed_state, receiver_state, defender_state, video, slider,
             direction, restart, ground],
            [*results, receiver_state, defender_state],
        )
        auto_defender_btn.click(
            on_auto_defender,
            [frame_state, auto_state, manual_state, removed_state, receiver_state, video, slider, direction, restart,
             ground],
            [*results, defender_state],
        )
    return demo


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build().launch(server_name="127.0.0.1")
