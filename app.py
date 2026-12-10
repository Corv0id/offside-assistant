"""Gradio demo: upload a clip (or a still), pick the kick frame, click the receiver.

    uv run python app.py        # http://127.0.0.1:7860
"""

import logging
from functools import lru_cache

import cv2
import gradio as gr
import numpy as np

from pipeline.analyze import AnalysisResult, Detectors, analyze_frame
from pipeline.project import GROUND_POINTS


DIRECTIONS = {
    "auto (from the defending keeper / team)": "auto",
    "attack towards the right goal (x = 105)": 1,
    "attack towards the left goal (x = 0)": -1,
}
RESTARTS = ["open_play", "goal_kick", "throw_in", "corner_kick"]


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


def on_video(path):
    if not path:
        return gr.update(maximum=0, value=0, visible=False), None, None
    n, fps = video_info(path)
    frame = read_frame(path, 0)
    return (
        gr.update(minimum=0, maximum=max(n - 1, 0), value=0, step=1, visible=True, label=f"kick frame ({fps:.0f} fps)"),
        to_rgb(frame) if frame is not None else None,
        frame,
    )


def on_slider(path, index):
    frame = read_frame(path, index) if path else None
    return (to_rgb(frame) if frame is not None else None), frame


def on_still(image):
    if image is None:
        return None, None
    return image, cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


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


def annotation(path, index, click, direction, restart) -> str:
    """One situation for eval/situations.json, so a demo click can be recorded as-is."""
    import json
    from pathlib import Path

    item = {"clip": Path(path).name if path else None, "kick_frame": int(index or 0),
            "click": [int(click[0]), int(click[1])], "direction": DIRECTIONS[direction], "restart": restart,
            "expected": "?"}
    return f"\n\n**Annotation** `{json.dumps(item)}`"


def on_click(frame_bgr, path, index, direction, restart, ground_point, evt: gr.SelectData):
    if frame_bgr is None:
        raise gr.Error("Load a clip or an image first.")
    det = detectors().players.detect(frame_bgr)
    r = analyze_frame(
        frame_bgr,
        tuple(evt.index),
        direction=DIRECTIONS[direction],
        restart=restart,
        ground_point=ground_point,
        detections=det,
        detectors=detectors(),
    )
    notes = diagnostics(r) + annotation(path, index, evt.index, direction, restart)
    return notes, to_rgb(r.frame_image), to_rgb(r.topdown_image), to_rgb(r.calibration_image)


def build() -> gr.Blocks:
    with gr.Blocks(title="Offside Assistant") as demo:
        gr.Markdown(
            "# Semi-automated offside assistant\n"
            "Upload a clip, move the slider to the frame where the ball is played, then **click the receiver**. "
            "You pick the kick frame and the receiver, as in semi-automated VAR; the tool calibrates the camera, "
            "finds the second-last defender and the ball, and returns *too close to call* when the margin is inside "
            "this situation's measurement uncertainty."
        )
        frame_state = gr.State(None)
        with gr.Row():
            with gr.Column(scale=1):
                video = gr.Video(label="clip", sources=["upload"])
                still = gr.Image(label="…or a still frame", type="numpy", sources=["upload"])
                slider = gr.Slider(label="kick frame", visible=False)
                direction = gr.Radio(list(DIRECTIONS), value=next(iter(DIRECTIONS)), label="attack direction")
                restart = gr.Dropdown(RESTARTS, value="open_play", label="restart")
                ground = gr.Dropdown(sorted(GROUND_POINTS), value="bottom_center", label="ground point")
            with gr.Column(scale=2):
                frame_view = gr.Image(label="kick frame: click the receiver", type="numpy", interactive=False)
                verdict = gr.Markdown()
        with gr.Row():
            result_view = gr.Image(label="offside line", type="numpy", interactive=False)
            topdown_view = gr.Image(label="top-down", type="numpy", interactive=False)
        calib_view = gr.Image(label="calibration overlay (magenta = projected pitch lines)", type="numpy",
                              interactive=False)

        video.change(on_video, video, [slider, frame_view, frame_state])
        slider.release(on_slider, [video, slider], [frame_view, frame_state])
        still.upload(on_still, still, [frame_view, frame_state])
        frame_view.select(
            on_click,
            [frame_state, video, slider, direction, restart, ground],
            [verdict, result_view, topdown_view, calib_view],
        )
    return demo


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build().launch(server_name="127.0.0.1")
