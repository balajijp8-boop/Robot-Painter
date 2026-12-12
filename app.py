"""Chat-based frontend for the robot painter pipeline. Upload an image,
then type commands (greyscale, skeleton, edges, stencil, paint it, paint
it for real) to preview transforms and drive the actual physical MuJoCo
painting pipeline built in sim/, rl/, and stroke_plan/. Every transform
here is a thin wrapper around code that already exists and was already
validated tonight - this just exposes it through a UI instead of the CLI.

    python app.py
"""
from __future__ import annotations

import json
import os
import re
import time
import uuid
from typing import Literal

import cv2
import gradio as gr
import numpy as np
from PIL import Image
from pydantic import BaseModel
from skimage.morphology import skeletonize

from stroke_plan.stencil import generate_stencil, render_stencil
from stroke_plan.vector_paint import plan_image, plan_within_budget, render_fast

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(REPO_ROOT, "out", "frontend")
os.makedirs(FRONTEND_DIR, exist_ok=True)
# 1:1 pipeline (stroke_plan/vector_paint.py -> sim/paint_4k.py). The budget keeps a run
# under ~30 min: the sim paints ~100 strokes/s on 14 workers (measured on the 118,697-stroke
# South Park run, 1154s). Flat art fits at full 4K; photos step down in resolution.
PAINT_4K_BUDGET = 150_000
SIM_STROKES_PER_SEC = 100
VIDEO_SECONDS = 60


def _estimate_minutes(n_strokes: int) -> float:
    return n_strokes / SIM_STROKES_PER_SEC / 60 + 4  # + ~4 min to render the video


def _save(img: np.ndarray) -> str:
    path = os.path.join(FRONTEND_DIR, f"{uuid.uuid4().hex[:10]}.png")
    Image.fromarray(img).save(path)
    return path


def _load(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def _resize_max_dim(img: np.ndarray, max_dim: int = 512) -> np.ndarray:
    h, w = img.shape[:2]
    scale = max_dim / max(h, w)
    if scale >= 1.0:
        return img
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def to_greyscale(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def to_skeleton(img: np.ndarray) -> np.ndarray:
    # Was: Otsu-threshold the whole image into two regions, skeletonize whichever
    # side looked like "foreground". Real bug, caught live: on a busy photographic
    # image (lots of local contrast, no single coherent light/dark split) Otsu can
    # produce a near-empty minority region - skeletonize(near-empty) is near-empty,
    # so the output was a blank white canvas. Confirmed directly: a live "paint it
    # for real" run painted 295 strokes that were all pure white because of this.
    # Fixed by skeletonizing Canny edges instead of a global-threshold region mask -
    # Canny finds edges from *local* contrast, so it can't degenerate to empty on a
    # non-uniform image the way one global threshold can.
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 80, 160) > 0
    skel = skeletonize(edges)
    out = np.full_like(gray, 255)
    out[skel] = 0
    return cv2.cvtColor(out, cv2.COLOR_GRAY2RGB)


def to_edges(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 80, 160)
    return cv2.cvtColor(255 - edges, cv2.COLOR_GRAY2RGB)  # white bg / black lines reads as a sketch, not the raw Canny mask


def to_stencil(img: np.ndarray) -> np.ndarray:
    regions, canvas_size = generate_stencil(_save(img))
    return render_stencil(regions, canvas_size)


def to_preview(path: str) -> tuple[np.ndarray, object]:
    """Fast 1:1 stroke-plan preview at 1280px (the real run plans at up to 4K)."""
    plan, _, _ = plan_image(path, 0, max_side=1280)
    return render_fast(plan), plan


HELP = (
    "Commands: **greyscale**, **skeleton**, **edges** (sketch/outline), **stencil** (posterize), "
    "**paint it** (fast 1:1 stroke-plan preview, not physical), "
    "**robot, paint it ...** - the trained VLA policy paints it on the simulated robot following "
    "your words, e.g. \"robot paint it with sharp detail\", \"robot paint it as a flat poster\", "
    "\"robot paint it loosely\", \"robot paint it, faces sharp and background loose\". You get the "
    "VLA's plan, the world model's preview, then the video of the arm painting it (first pass + the "
    "closed-loop correction pass after the VLA looks at the canvas) and the final painted canvas. "
    "Takes ~20-45 min. (**paint it for real** also works = sharp detail), "
    "**reset** (back to the original upload). You can also just say what you want in your own "
    "words - it'll figure out which command you meant (needs GEMINI_API_KEY set; falls back to "
    "keyword matching without it)."
)

ACTIONS: dict[str, tuple[callable, str]] = {
    "greyscale": (to_greyscale, "Here's the greyscale version."),
    "skeleton": (to_skeleton,
                 "Here's the skeleton (Canny edges, thinned to guaranteed 1px-wide lines). "
                 "Similar to \"edges\" but with clean single-pixel lines instead of edges that can be "
                 "a few pixels thick at strong boundaries."),
    "edges": (to_edges, "Here's the edge/sketch version."),
    "stencil": (to_stencil, "Here's the stencil (posterized) version."),
}

# --- intent classification: Gemini first (understands free-form phrasing), regex fallback
# (only fires with no API key, or if the call fails) so the chat still works either way. ---

REGEX_ACTIONS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bresume\b|\bcontinue\b|\bfinish (it|the painting)\b"), "resume"),
    (re.compile(r"reset|\boriginal\b|\bundo\b"), "reset"),
    (re.compile(r"for real|physically|\brobot\b|\bvla\b|actually paint"), "paint_real"),
    (re.compile(r"\bpaint\b|\bdraw\b|\bpreview\b|\bbrush\b"), "paint_preview"),
    (re.compile(r"grey ?scale|gray ?scale|\bgray\b|\bgrey\b|black and white|\bbw\b"), "greyscale"),
    (re.compile(r"skeleton"), "skeleton"),
    (re.compile(r"\bedges?\b|sketch|outline|line ?art|line ?drawing|\bcanny\b"), "edges"),
    (re.compile(r"stencil|posteri[sz]e|\bposter\b"), "stencil"),
]
STROKE_COUNT_RE = re.compile(r"(\d+)\s*strokes?")
ACTION_NAMES = Literal["greyscale", "skeleton", "edges", "stencil", "paint_preview", "paint_real", "resume", "reset", "help"]


class Intent(BaseModel):
    action: ACTION_NAMES
    n_strokes: int | None = None


INTENT_SYSTEM_PROMPT = """You are the command router for a chat UI in front of a robot-painting \
system. The user is looking at an uploaded image and typing free-form requests. Map their message \
to exactly one action:

- greyscale: convert to black-and-white / grayscale
- skeleton: the literal morphological skeleton (thin centerlines) - only when they specifically say \
"skeleton" or "skeletonize"
- edges: a clean line-drawing / sketch / outline look (edge detection) - this is what people usually \
mean by "line drawing", "outline", "sketch", or casually "skeleton image"
- stencil: posterized / flat-color / bold graphic look
- paint_preview: a fast 2D preview of the brush-stroke painting (default unless they clearly want the \
physical robot)
- paint_real: have the robot arm ACTUALLY physically paint it in the MuJoCo simulation - only for a \
clear ask for the real/physical robot, not just "paint it". Put a stroke count in n_strokes if they gave one.
- reset: go back to the original uploaded image
- help: doesn't clearly match any of the above, or is a general question

Be generous with casual phrasing - "make it black and white", "can you posterize this", "have the \
robot paint this for real", "go back to the original" should all map correctly even without the exact word."""


def classify_intent_gemini(message: str, max_retries: int = 2) -> tuple[Intent | None, str | None]:
    """Returns (intent, failure_reason). failure_reason is None on success."""
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GEMINI_KEY")
    if not api_key:
        return None, "no GEMINI_API_KEY set"
    try:
        from google import genai
        from google.genai import types
        from google.genai.errors import ClientError, ServerError
    except ImportError:
        return None, "google-genai not installed"

    client = genai.Client(api_key=api_key)
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model="gemini-flash-latest",
                contents=[message],
                config=types.GenerateContentConfig(
                    system_instruction=INTENT_SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    response_schema=Intent,
                    # No default timeout on this call - confirmed directly, a stalled
                    # connection hung the whole chat UI indefinitely (60s+, no error, no
                    # response) rather than failing into the regex/help fallback like a
                    # normal error does. 12s is generous for a text-only classification call.
                    http_options=types.HttpOptions(timeout=12_000),
                ),
            )
            return response.parsed, None
        except ServerError as exc:
            if "503" not in str(exc) and "UNAVAILABLE" not in str(exc):
                return None, f"Gemini error: {exc}"
            time.sleep(2 ** attempt * 2)
        except ClientError as exc:
            # 429 RESOURCE_EXHAUSTED is the free tier's daily quota (seen in practice: 20
            # req/day for this model) - a hard daily cap, not a transient overload, so
            # retrying within the same run just burns more of an already-exhausted quota.
            reason = "Gemini free-tier daily quota exceeded" if "429" in str(exc) else f"Gemini error: {exc}"
            return None, reason
        except Exception as exc:
            return None, f"Gemini error: {exc}"
    return None, "Gemini still unavailable after retries"


def classify_intent_regex(text: str) -> str:
    for pattern, action in REGEX_ACTIONS:
        if pattern.search(text):
            return action
    return "help"


def classify_intent(message: str) -> tuple[str, int | None, str | None]:
    """Returns (action, n_strokes, gemini_failure_reason). Regex is the fast/free path for
    the obvious cases (works instantly, costs nothing); Gemini is only called to interpret
    messages regex couldn't match at all, so the scarce free daily quota goes toward the
    cases that actually need real understanding instead of being burned on "greyscale"."""
    text = message.strip().lower()
    m = STROKE_COUNT_RE.search(text)
    n_strokes = int(m.group(1)) if m else None

    regex_action = classify_intent_regex(text)
    if regex_action != "help":
        return regex_action, n_strokes, None

    intent, reason = classify_intent_gemini(message)
    if intent is not None:
        return intent.action, intent.n_strokes or n_strokes, None
    return "help", n_strokes, reason


def handle_upload(path, _original):
    if path is None:
        return [], None, None, None
    # Transforms run on a 512px copy (fast); the full-resolution upload is kept separately
    # for "paint it for real", which paints 1:1 at up to 4K.
    img = _load(path)
    source_path = _save(img)
    resized_path = _save(_resize_max_dim(img))
    return ([{"role": "assistant", "content": f"Image loaded ({img.shape[1]}x{img.shape[0]}). " + HELP}],
            resized_path, resized_path, source_path)


def handle_reset(_current, original):
    if original is None:
        return gr.update(), [{"role": "assistant", "content": "Nothing uploaded yet."}]
    return original, [{"role": "assistant", "content": "Back to the original upload."}]


_VLAS: dict = {}  # checkpoint -> loaded VLA (the SmolVLM encoder is shared between them)
HUMAN_BUDGET = 230_000
DEFAULT_INSTRUCTION = "paint this with sharp photographic detail"


def _vla_instruction(message: str) -> str:
    """The chat message is the VLA's language instruction, minus the robot-trigger words."""
    text = re.sub(r"(?i)\b(hey|please|pls|robot|vla|for real|physically|actually|can you|paint it|paint this|paint)\b",
                  " ", message)
    text = re.sub(r"[\s,.!?:-]+", " ", text).strip()
    return text if len(text) >= 4 else DEFAULT_INSTRUCTION


def _get_vla(ckpt: str, log):
    from vla.paint import VLA
    from vla.policy import FiLMUNet
    import torch
    if ckpt not in _VLAS:
        log(f"Loading the VLA (SmolVLM backbone + {os.path.basename(ckpt)})...")
        if _VLAS:  # reuse the already-loaded encoder, only swap the policy weights
            v = VLA.__new__(VLA)
            base = next(iter(_VLAS.values()))
            v.device, v.enc = base.device, base.enc
            v.policy = FiLMUNet().to(v.device).eval()
            v.policy.load_state_dict(torch.load(ckpt, map_location=v.device)["state_dict"])
        else:
            v = VLA(ckpt)
        _VLAS[ckpt] = v
    return _VLAS[ckpt]


def _vla_paint_stream(source_path: str, instruction: str, human: bool = True):
    """Runs vla.paint.run (or run_human) in a thread and yields ("log", text) /
    ("image", path) / ("done", result)."""
    import queue
    import threading

    q: queue.Queue = queue.Queue()
    out_dir = os.path.join(REPO_ROOT, "out")
    tag = f"vla_{uuid.uuid4().hex[:8]}"

    def work():
        try:
            from vla.paint import run, run_human
            log = lambda m: q.put(("log", m))
            if human:
                ckpt = os.path.join(out_dir, "vla_policy_human.pt")
                res = run_human(source_path, tag, budget=HUMAN_BUDGET, vla=_get_vla(ckpt, log), log=log,
                                final_instruction=instruction)
            else:
                ckpt = os.path.join(out_dir, "vla_policy.pt")
                res = run(source_path, instruction, tag, budget=PAINT_4K_BUDGET, vla=_get_vla(ckpt, log), log=log)
            q.put(("done", res))
        except Exception as exc:  # surfaced in the chat
            q.put(("error", repr(exc)[-1500:]))

    threading.Thread(target=work, daemon=True).start()
    preview_sent = False
    while True:
        kind, val = q.get()
        yield kind, val
        # human mode: show the VLA's stage target, then the robot's canvas after each stage
        m = re.match(r"stage (\d) \(", val) if kind == "log" else None
        if m:
            yield "image", os.path.join(out_dir, f"{tag}_stage{m.group(1)}_target.png")
        m = re.match(r"stage (\d) painted", val) if kind == "log" else None
        if m:
            yield "image", os.path.join(out_dir, f"{tag}_s{m.group(1)}_canvas.png")
        if kind == "log" and val.startswith("pass 1:") and not preview_sent:
            preview_sent = True
            prev = [f for f in os.listdir(os.path.join(REPO_ROOT, "out")) if f.endswith("_wm_preview.png")]
            if prev:
                newest = max(prev, key=lambda f: os.path.getmtime(os.path.join(REPO_ROOT, "out", f)))
                yield "image", os.path.join(REPO_ROOT, "out", newest)
        if kind in ("done", "error"):
            return


def _paint_4k(source_path: str) -> tuple[str, str, str]:
    """Plan the full-resolution upload 1:1 (largest canvas within PAINT_4K_BUDGET strokes)
    and have the simulated arm paint every stroke via sim.paint_4k (subprocess: it runs its
    own pool of physics workers). Returns (video_path, canvas_png_path, summary)."""
    import subprocess
    import sys

    t0 = time.time()
    plan, _, _ = plan_within_budget(source_path, PAINT_4K_BUDGET)
    tag = f"frontend4k_{uuid.uuid4().hex[:8]}"
    plan_path = os.path.join(REPO_ROOT, "out", f"{tag}_plan.json")
    with open(plan_path, "w") as f:
        json.dump(plan.to_dict(), f)

    workers = max(1, (os.cpu_count() or 4) - 2)
    result = subprocess.run(
        [sys.executable, "-u", "-m", "sim.paint_4k", plan_path, "--workers", str(workers),
         "--tag", tag, "--seconds", str(VIDEO_SECONDS)],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    video = os.path.join(REPO_ROOT, "out", f"{tag}_painting_h264.mp4")
    canvas = os.path.join(REPO_ROOT, "out", f"{tag}_canvas.png")
    if result.returncode != 0 or not os.path.exists(video):
        tail = (result.stdout + result.stderr).strip()[-800:]
        raise RuntimeError(f"robot run failed (exit {result.returncode}):\n{tail}")
    stats = next((l for l in result.stdout.splitlines() if l.startswith("strokes with contact")), "")
    w, h = plan.canvas_size
    return video, canvas, f"{w}x{h}, {len(plan.strokes):,} strokes, {(time.time() - t0) / 60:.1f} min. {stats}"


OUT_DIR = os.path.join(REPO_ROOT, "out")
_PART = re.compile(r"_(s\d|detail|robot|small)_painting\.mp4$")


def finished_runs() -> list[str]:
    """Tags of robot paintings that have a final video (newest first), wherever they
    were run from (this UI, the CLI, or vla.resume_human)."""
    vids = [f for f in os.listdir(OUT_DIR) if f.endswith("_painting.mp4") and not _PART.search(f)]
    vids.sort(key=lambda f: os.path.getmtime(os.path.join(OUT_DIR, f)), reverse=True)
    return [f[: -len("_painting.mp4")] for f in vids]


def run_result(tag: str) -> tuple[str | None, str | None]:
    """(video, final canvas) of a finished run."""
    video = os.path.join(OUT_DIR, f"{tag}_painting.mp4")
    web = os.path.join(OUT_DIR, f"{tag}_robot_painting.mp4")  # smaller browser-friendly copy
    video = web if os.path.exists(web) else video
    canvases = [os.path.join(OUT_DIR, f"{tag}_{p}_canvas.png") for p in ("detail", "p2", "s3", "s2", "s1")]
    canvases.append(os.path.join(OUT_DIR, f"{tag}_canvas.png"))
    canvas = next((c for c in canvases if os.path.exists(c)), None)
    return (video if os.path.exists(video) else None), canvas


def show_run(tag):
    if not tag:
        return gr.update(), gr.update()
    video, canvas = run_result(tag)
    return video, canvas or gr.update()


def interrupted_run() -> str | None:
    """Newest human-style run that has stage plans but no final video."""
    tags = {f[: -len("_s1_plan.json")] for f in os.listdir(OUT_DIR) if f.endswith("_s1_plan.json")}
    tags = [t for t in tags if not os.path.exists(os.path.join(OUT_DIR, f"{t}_painting.mp4"))]
    return max(tags, key=lambda t: os.path.getmtime(os.path.join(OUT_DIR, f"{t}_s1_plan.json")), default=None)


def _resume_stream(tag: str):
    """Runs vla.resume_human as a subprocess and yields its progress lines."""
    import subprocess
    import sys
    workers = os.environ.get("PAINT_WORKERS", str(max(1, (os.cpu_count() or 4) - 2)))
    proc = subprocess.Popen([sys.executable, "-u", "-m", "vla.resume_human", tag, "--workers", workers],
                            cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        line = line.strip()
        if line.startswith(("stage", "detail", "done")):
            yield line
    if proc.wait() != 0:
        raise RuntimeError(f"resume failed (exit {proc.returncode})")


def add_user_message(message, history):
    """Appends the user's turn and clears the textbox - wired as its own fast event
    ahead of handle_message so the user's message shows up immediately instead of
    waiting for classify_intent/painting to finish first. Previously handle_message
    appended the user turn itself as its very first line, meaning the user's own
    message didn't render until that (potentially slow - Gemini classification can
    take up to ~12s, "paint it for real" takes minutes) generator's first yield."""
    return history + [{"role": "user", "content": message}], ""


def _as_text(content) -> str:
    """The Chatbot component round-trips a plain string we stored into its own
    normalized content shape (a list of {"text": ..., "type": "text"} parts) by the
    time the next chained event reads it back - confirmed directly from the live
    server traceback (`AttributeError: 'list' object has no attribute 'strip'` in
    classify_intent), not assumed. Handles both shapes so handle_message gets a
    plain string either way."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return str(content)


def handle_message(history, image_path, original_path, source_path, human=True):
    message = _as_text(history[-1]["content"])
    if image_path is None:
        yield history + [{"role": "assistant", "content": "Upload an image first."}], image_path, gr.update()
        return

    action, n_strokes, fail_reason = classify_intent(message)

    if action == "resume":
        tag = interrupted_run()
        if tag is None:
            yield history + [{"role": "assistant", "content": "No interrupted painting to resume - every run "
                              "has its video. Pick one under **Past paintings** to watch it."}], image_path, gr.update()
            return
        lines = [f"Resuming **{tag}** from its last finished stage (finished stages are not repainted)."]
        msg = lambda: history + [{"role": "assistant", "content": "\n\n".join(lines)}]
        yield msg(), image_path, gr.update()
        try:
            for line in _resume_stream(tag):
                lines.append(line)
                yield msg(), image_path, gr.update()
        except Exception as exc:
            lines.append(f"That failed: {exc}")
            yield msg(), image_path, gr.update()
            return
        video, canvas = run_result(tag)
        lines.append("Final painted canvas is on the left, the video of the robot painting it is above.")
        yield msg(), canvas or image_path, video
        return

    if action == "reset":
        yield history + [{"role": "assistant", "content": "Back to the original upload."}], original_path, gr.update()
        return

    if action == "paint_real":
        if source_path is None:
            yield history + [{"role": "assistant", "content": "Upload an image first."}], image_path, gr.update()
            return
        instruction = _vla_instruction(message)
        mode = ("human-style: block-in -> build-up -> refine -> detail, each stage planned by the VLA "
                "from the robot's real canvas" if human else "two passes: plan, then closed-loop correction")
        lines = [f"VLA instruction: **{instruction}**. The robot will paint it in the sim, {mode} (~30-70 min)."]
        shown = image_path

        def msg():
            return history + [{"role": "assistant", "content": "\n\n".join(lines)}]

        yield msg(), shown, gr.update()
        for kind, val in _vla_paint_stream(source_path, instruction, human):
            if kind == "log":
                lines.append(val)
            elif kind == "image":
                if not os.path.exists(val):
                    continue
                shown = val
                if val.endswith("_wm_preview.png"):
                    lines.append("*(showing the world model's preview of what the robot will paint)*")
                elif "_target" in val:
                    lines.append("*(showing what the VLA asks for in this stage)*")
                else:
                    lines.append("*(showing the robot's canvas after this stage)*")
            elif kind == "error":
                lines.append(f"That failed: {val}")
                yield msg(), shown, gr.update()
                return
            elif kind == "done":
                lines.append("Final painted canvas is on the left, the video of the robot painting it is above.")
                yield msg(), val["canvas"], val["video"]
                return
            yield msg(), shown, gr.update()
        return

    if action == "paint_preview":
        out, plan = to_preview(source_path or image_path)
        new_path = _save(out)
        yield history + [{"role": "assistant",
                           "content": f"1:1 stroke-plan preview at 1280px ({len(plan.strokes):,} strokes) - not "
                                      f"physically executed. Say \"paint it for real\" to have the robot "
                                      f"paint it at up to 4K."}], new_path, gr.update()
        return

    if action in ACTIONS:
        fn, reply = ACTIONS[action]
        img = _load(image_path)
        new_path = _save(fn(img))
        yield history + [{"role": "assistant", "content": reply}], new_path, gr.update()
        return

    # Neither regex nor Gemini could place this message - say why (a stale key, an
    # exhausted quota, or genuinely just an unrecognized request all need different
    # reactions from the user, so don't collapse them into one silent "didn't understand").
    reason_note = f" *(tried the free-form interpreter first: {fail_reason})*" if fail_reason else ""
    yield history + [{"role": "assistant", "content": HELP + reason_note}], image_path, gr.update()


with gr.Blocks(title="Robot Painter") as demo:
    gr.Markdown(
        "# Robot Painter\n"
        "Upload an image, then ask for a transform (**greyscale**, **skeleton**, **edges**, **stencil**), "
        "**paint it** for a quick stroke-plan preview, or **robot paint it**: the VLA plans it and the simulated arm "
        "paints it with real paint in stages, like a human painter; you watch each stage, then get the "
        "video and the painted canvas."
    )
    original_state = gr.State(None)
    source_state = gr.State(None)  # full-resolution upload

    with gr.Accordion("How it works (pipeline)", open=False):
        gr.Image(os.path.join(REPO_ROOT, "out", "pipeline.png"), show_label=False, interactive=False)
    video_output = gr.Video(label="Robot Painting", visible=True)

    with gr.Row():
        with gr.Column(scale=1):
            image_upload = gr.Image(type="filepath", label="Upload")
            image_current = gr.Image(type="filepath", label="Current", interactive=False)
            reset_btn = gr.Button("Reset to original")
            human_mode = gr.Checkbox(True, label="Paint like a human: block-in -> build-up -> refine -> detail "
                                                 "(VLA trained on real painter videos)")
        with gr.Column(scale=1):
            chat = gr.Chatbot(height=520, label="Chat")
            msg = gr.Textbox(
                placeholder="e.g. greyscale / skeleton / edges / stencil / paint it / paint it for real",
                show_label=False,
            )

    image_upload.change(handle_upload, inputs=[image_upload, original_state],
                         outputs=[chat, image_current, original_state, source_state])
    msg.submit(add_user_message, inputs=[msg, chat], outputs=[chat, msg]).then(
        handle_message, inputs=[chat, image_current, original_state, source_state, human_mode],
        outputs=[chat, image_current, video_output])
    with gr.Row():
        runs_dd = gr.Dropdown(choices=finished_runs(), label="Past paintings (video + final canvas)", scale=4)
        refresh_btn = gr.Button("Refresh", scale=1)
    runs_dd.change(show_run, inputs=runs_dd, outputs=[video_output, image_current])
    refresh_btn.click(lambda: gr.update(choices=finished_runs()), outputs=runs_dd)
    reset_btn.click(handle_reset, inputs=[image_current, original_state], outputs=[image_current, chat])

if __name__ == "__main__":
    demo.queue().launch(show_error=True)
