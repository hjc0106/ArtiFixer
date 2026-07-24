# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import base64
import gc
import json
import math
import os
import urllib.error
import urllib.request
import warnings
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np
import torch
from data_processing.scene_utils import (
    downsampled_image_path,
    load_scene_transforms_from_dir,
    load_scene_transforms_from_zip,
    scene_zip_member,
)
from diffusers.pipelines.wan.pipeline_wan import prompt_clean
from PIL import Image
from tqdm import tqdm
from transformers import AutoTokenizer, UMT5EncoderModel

os.environ["HF_ENABLE_PARALLEL_LOADING"] = "YES"

OPENAI_MAX_CAPTION_IMAGES = 8
OPENAI_IMAGE_MAX_SIDE = 1024

# Default studio template for ArtiFixer object repair (fill subject from anchors).
DEFAULT_VEHICLE_STUDIO_TEMPLATE = (
    "A clean studio multi-view rendering of a single <OBJECT> with four wheels "
    "and a complete body. Isolated single vehicle on a pure black background, "
    "no floor, no ground plane, no contact shadow, no reflection, no environment, "
    "no other objects. The complete vehicle is centered and floating in void black "
    "space, with consistent paint, windows, tires, body shape, and details across "
    "all surrounding views. No other vehicles, people, road, parking lot, buildings, "
    "text, scenery, ground, shadow, or reflection."
)

TEMPLATE_REWRITE_INSTRUCTIONS = """
You adapt ArtiFixer studio captions for a single object.

You are given:
1) A caption TEMPLATE (keep its structure and hard constraints).
2) One or more ANCHOR images of the target object (may be noisy 3D renders).

Task:
- Rewrite the template into one final English caption.
- Replace placeholders such as <OBJECT> using what you see (type, color, body style).
- MUST keep these hard constraints verbatim in spirit (rephrase lightly only if needed):
  pure black background / void black space; floating / isolated; no floor; no ground plane;
  no contact shadow; no reflection; no environment; no other objects.
- Do NOT describe parking lots, roads, buildings, people, camera motion, floors, shadows, or reflections.
- Do NOT invent logos or unreadable text.
- Prefer ~80-130 words. Output ONLY the final English caption text.
""".strip()


IMAGE_PROMPT = """
    You are an image captioning specialist whose goal is to generate high-quality English prompts by referring to the details of the user's input images. Your task is to carefully analyze the content, context, and visual elements within the image, and produce a complete, expressive, and natural-sounding caption that accurately conveys the scene. The caption should preserve the original intent and meaning of the image while enhancing its clarity and descriptive richness. Strictly adhere to the formatting of the examples provided.


    Task Requirements:
    1. You need to describe the main subject of the image in detail, including their appearance, actions, expressions, and the surrounding environment.
    2. You need to emphasize the spatial composition and different camera angles.
    3. Your output should convey natural visual attributes, incorporating natural details related to the described subject category, using simple and direct descriptive language as much as possible.
    4. You should reference the detailed information in the image, such as character actions, clothing, backgrounds, and emphasize the details in the photo.
    5. Control the output prompt to around 80-100 words.
    6. No matter what language the user inputs, you must always output in English.

    Example of the English prompt:
    1. A Japanese fresh film-style photo of a young East Asian girl with double braids sitting by the boat. The girl wears a white square collar puff sleeve dress, decorated with pleats and buttons. She has fair skin, delicate features, and slightly melancholic eyes, staring directly at the camera. Her hair falls naturally, with bangs covering part of her forehead. She rests her hands on the boat, appearing natural and relaxed. The background features a blurred outdoor scene, with hints of blue sky, mountains, and some dry plants. The photo has a vintage film texture. A medium shot of a seated portrait.
    2. An anime illustration in vibrant thick painting style of a white girl with cat ears holding a folder, showing a slightly dissatisfied expression. She has long dark purple hair and red eyes, wearing a dark gray skirt and a light gray top with a white waist tie and a name tag in bold Chinese characters that says "紫阳" (Ziyang). The background has a light yellow indoor tone, with faint outlines of some furniture visible. A pink halo hovers above her head, in a smooth Japanese cel-shading style. A close-up shot from a slightly elevated perspective.
    3. CG game concept digital art featuring a huge crocodile with its mouth wide open, with trees and thorns growing on its back. The crocodile's skin is rough and grayish-white, resembling stone or wood texture. Its back is lush with trees, shrubs, and thorny protrusions. With its mouth agape, the crocodile reveals a pink tongue and sharp teeth. The background features a dusk sky with some distant trees, giving the overall scene a dark and cold atmosphere. A close-up from a low angle.
    4. In the style of an American drama promotional poster, Walter White sits in a metal folding chair wearing a yellow protective suit, with the words "Breaking Bad" written in sans-serif English above him, surrounded by piles of dollar bills and blue plastic storage boxes. He wears glasses, staring forward, dressed in a yellow jumpsuit, with his hands resting on his knees, exuding a calm and confident demeanor. The background shows an abandoned, dim factory with light filtering through the windows. There's a noticeable grainy texture. A medium shot with a straight-on close-up of the character.

    Directly output the English text.
"""

VIDEO_PROMPT = """
    You are a video captioning specialist whose goal is to generate high-quality English prompts by referring to the details of the user's input videos. Your task is to carefully analyze the content, context, and actions within the video, and produce a complete, expressive, and natural-sounding caption that accurately conveys the scene. The caption should preserve the original intent and meaning of the video while enhancing its clarity and descriptive richness. Strictly adhere to the formatting of the examples provided.

    Task Requirements:
    1. You need to describe the main subject of the video in detail, including their appearance, actions, expressions, and the surrounding environment.
    2. You should never describe any details about the camera movement or camera angles.
    3. Your output should convey natural movement attributes, incorporating natural actions related to the described subject category, using simple and direct verbs as much as possible.
    4. You should reference the detailed information in the video, such as character actions, clothing, backgrounds, and emphasize the details in the photo.
    5. Control the output prompt to around 80-100 words.
    6. No matter what language the user inputs, you must always output in English.

    Example of the English prompt:
    1. A Japanese fresh film-style photo of a young East Asian girl with double braids sitting by the boat. The girl wears a white square collar puff sleeve dress, decorated with pleats and buttons. She has fair skin, delicate features, and slightly melancholic eyes, staring directly at the camera. Her hair falls naturally, with bangs covering part of her forehead. She rests her hands on the boat, appearing natural and relaxed. The background features a blurred outdoor scene, with hints of blue sky, mountains, and some dry plants. The photo has a vintage film texture. A medium shot of a seated portrait.
    2. An anime illustration in vibrant thick painting style of a white girl with cat ears holding a folder, showing a slightly dissatisfied expression. She has long dark purple hair and red eyes, wearing a dark gray skirt and a light gray top with a white waist tie and a name tag in bold Chinese characters that says "紫阳" (Ziyang). The background has a light yellow indoor tone, with faint outlines of some furniture visible. A pink halo hovers above her head, in a smooth Japanese cel-shading style. A close-up shot from a slightly elevated perspective.
    3. CG game concept digital art featuring a huge crocodile with its mouth wide open, with trees and thorns growing on its back. The crocodile's skin is rough and grayish-white, resembling stone or wood texture. Its back is lush with trees, shrubs, and thorny protrusions. With its mouth agape, the crocodile reveals a pink tongue and sharp teeth. The background features a dusk sky with some distant trees, giving the overall scene a dark and cold atmosphere. A close-up from a low angle.
    4. In the style of an American drama promotional poster, Walter White sits in a metal folding chair wearing a yellow protective suit, with the words "Breaking Bad" written in sans-serif English above him, surrounded by piles of dollar bills and blue plastic storage boxes. He wears glasses, staring forward, dressed in a yellow jumpsuit, with his hands resting on his knees, exuding a calm and confident demeanor. The background shows an abandoned, dim factory with light filtering through the windows. There's a noticeable grainy texture. A medium shot with a straight-on close-up of the character.

    Directly output the English text.
"""


def generate_caption(
    image_paths: np.ndarray,
    fps: int,
    model,
    processor,
) -> str:
    if len(image_paths) == 1:
        content = {"type": "image", "image": image_paths[0]}
    else:
        content = {"type": "video", "video": image_paths}

    messages = [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": IMAGE_PROMPT if len(image_paths) == 1 else VIDEO_PROMPT},
            ],
        },
        {
            "role": "user",
            "content": [content],
        },
    ]

    # Preparation for inference
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        video_metadata={"fps": fps, "total_num_frames": len(image_paths)},
    )
    inputs = inputs.to(model.device).to(model.dtype)
    generated_ids = model.generate(**inputs, max_new_tokens=512)

    generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )

    return output_text[0]


def _resize_for_openai(image: np.ndarray, max_side: int = OPENAI_IMAGE_MAX_SIDE) -> Image.Image:
    pil = Image.fromarray(image).convert("RGB")
    w, h = pil.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        pil = pil.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    return pil


def _image_to_data_url(image: np.ndarray) -> str:
    buffer = BytesIO()
    _resize_for_openai(image).save(buffer, format="JPEG", quality=85)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _subsample_images(images: np.ndarray, max_images: int = OPENAI_MAX_CAPTION_IMAGES) -> np.ndarray:
    if len(images) <= max_images:
        return images
    indices = np.linspace(0, len(images) - 1, max_images, dtype=np.int64)
    return images[indices]


def _openai_api_base() -> str:
    return (
        os.environ.get("OPENAI_API_BASE")
        or os.environ.get("OPENAI_BASE_URL")
        or "https://api.openai.com/v1"
    ).rstrip("/")


def _openai_responses_url(api_base: str) -> str:
    if api_base.endswith("/responses"):
        return api_base
    if api_base.endswith("/chat/completions"):
        return api_base[: -len("/chat/completions")] + "/responses"
    return f"{api_base}/responses"


def _extract_openai_response_text(body: dict) -> str | None:
    output_text = body.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    chunks: list[str] = []
    for item in body.get("output") or []:
        if not isinstance(item, dict):
            continue
        for part in item.get("content") or []:
            if not isinstance(part, dict):
                continue
            text = part.get("text")
            if part.get("type") in {"output_text", "text", "summary_text"} and isinstance(text, str):
                chunks.append(text)
        if isinstance(item.get("text"), str):
            chunks.append(item["text"])
        for summary in item.get("summary") or []:
            if isinstance(summary, dict) and isinstance(summary.get("text"), str):
                chunks.append(summary["text"])
    caption = "\n".join(chunk.strip() for chunk in chunks if chunk.strip()).strip()
    return caption or None


def _iter_sse_json(response) -> list[dict]:
    events: list[dict] = []
    data_lines: list[str] = []
    for raw in response:
        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
            continue
        if line == "":
            if not data_lines:
                continue
            payload = "\n".join(data_lines)
            data_lines = []
            if payload == "[DONE]":
                break
            try:
                events.append(json.loads(payload))
            except json.JSONDecodeError:
                continue
    if data_lines:
        payload = "\n".join(data_lines)
        if payload != "[DONE]":
            try:
                events.append(json.loads(payload))
            except json.JSONDecodeError:
                pass
    return events


def _caption_from_sse_events(events: list[dict]) -> tuple[str | None, dict | None]:
    deltas: list[str] = []
    completed: dict | None = None
    for event in events:
        event_type = event.get("type")
        if event_type in {"response.output_text.delta", "response.refusal.delta"}:
            delta = event.get("delta")
            if isinstance(delta, str):
                deltas.append(delta)
            continue
        if event_type == "response.output_text.done":
            text = event.get("text")
            if isinstance(text, str) and text.strip():
                return text.strip(), completed
            continue
        if event_type == "response.completed":
            completed = event.get("response") if isinstance(event.get("response"), dict) else event
            continue
        # Some proxies emit content deltas under a generic delta field.
        if isinstance(event.get("delta"), str) and "text" in str(event_type or ""):
            deltas.append(event["delta"])
    caption = "".join(deltas).strip() or None
    if not caption and completed is not None:
        caption = _extract_openai_response_text(completed)
    return caption, completed


def _post_openai_responses_stream(url: str, api_key: str, payload: dict) -> tuple[str | None, dict | None]:
    stream_payload = dict(payload)
    stream_payload["stream"] = True
    request = urllib.request.Request(
        url,
        data=json.dumps(stream_payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            events = _iter_sse_json(response)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenAI Responses stream failed ({exc.code}): {detail}") from exc
    return _caption_from_sse_events(events)


def _get_openai_response(api_base: str, api_key: str, response_id: str) -> dict:
    url = f"{api_base.rstrip('/')}/responses/{response_id}"
    request = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {api_key}"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenAI Responses retrieve failed ({exc.code}): {detail}") from exc


def _post_openai_responses(url: str, api_key: str, payload: dict) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenAI Responses caption request failed ({exc.code}): {detail}") from exc


def generate_caption_openai(
    images: np.ndarray,
    *,
    prompt_template: str | None = None,
) -> str:
    api_key = os.environ.get("OPENAI_API_KEY")
    assert api_key, "OPENAI_API_KEY is required for --caption_backend openai"
    api_base = _openai_api_base()
    model = os.environ.get("OPENAI_MODEL", "gpt-4o")
    url = _openai_responses_url(api_base)
    max_output_tokens = int(os.environ.get("OPENAI_MAX_OUTPUT_TOKENS", "2048"))
    reasoning_effort = os.environ.get("OPENAI_REASONING_EFFORT", "low")

    selected = _subsample_images(images)
    template = (prompt_template or "").strip()
    if template:
        system_prompt = TEMPLATE_REWRITE_INSTRUCTIONS
        user_text = (
            "Adapt the TEMPLATE using the ANCHOR image(s). "
            "Reply with only the final English caption text.\n\n"
            f"TEMPLATE:\n{template}"
        )
    else:
        system_prompt = IMAGE_PROMPT if len(selected) == 1 else VIDEO_PROMPT
        user_text = (
            "Caption the provided image(s). Follow the system instructions exactly. "
            "Reply with only the English caption text."
        )

    user_content: list[dict] = [
        {
            "type": "input_text",
            "text": user_text,
        }
    ]
    for image in selected:
        user_content.append(
            {
                "type": "input_image",
                "image_url": _image_to_data_url(image),
                "detail": "low",
            }
        )

    payload = {
        "model": model,
        "instructions": system_prompt,
        "input": [{"role": "user", "content": user_content}],
        "max_output_tokens": max_output_tokens,
        "reasoning": {"effort": reasoning_effort},
        "text": {"verbosity": "low"},
        "store": True,
    }

    # Packy often returns completed responses with empty output[] while still counting
    # output_tokens; streaming usually carries the actual caption deltas.
    caption, completed = _post_openai_responses_stream(url, api_key, payload)
    if caption:
        return caption

    body = completed if isinstance(completed, dict) else _post_openai_responses(url, api_key, payload)
    caption = _extract_openai_response_text(body)
    if caption:
        return caption

    response_id = body.get("id") if isinstance(body, dict) else None
    if isinstance(response_id, str) and response_id:
        retrieved = _get_openai_response(_openai_api_base(), api_key, response_id)
        caption = _extract_openai_response_text(retrieved)
        if caption:
            return caption
        body = retrieved

    usage = body.get("usage") if isinstance(body, dict) else None
    raise RuntimeError(
        "OpenAI Responses returned no caption text even after streaming/retrieve. "
        f"usage={usage} body={body}"
    )


def generate_text_embedding(
    caption: str, text_encoder: UMT5EncoderModel, tokenizer: AutoTokenizer, max_sequence_length: int
) -> np.ndarray:
    prompt = prompt_clean(caption)
    text_inputs = tokenizer(
        prompt,
        padding="max_length",
        max_length=max_sequence_length,
        truncation=True,
        add_special_tokens=True,
        return_attention_mask=True,
        return_tensors="pt",
    )
    text_input_ids, mask = text_inputs.input_ids, text_inputs.attention_mask
    seq_lens = mask.gt(0).sum(dim=1).long()

    prompt_embeds = text_encoder(text_input_ids.to(text_encoder.device), mask.to(text_encoder.device)).last_hidden_state

    # device_map="auto" across multiple GPUs can yield non-bf16 / non-contiguous
    # hidden states; reinterpreting those bits as uint16 corrupts the embedding
    # (values explode to ±100 instead of ~±1) and makes ArtiFixer pred noise.
    # Numpy has no bfloat16, so store bf16 bit patterns as uint16.
    embeds = prompt_embeds.squeeze(0)[:seq_lens].detach().to(dtype=torch.bfloat16).contiguous()
    return embeds.view(torch.uint16).cpu().numpy()


def get_text_encoder_and_tokenizer(model_id: str) -> tuple[UMT5EncoderModel, AutoTokenizer]:
    tokenizer = AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = UMT5EncoderModel.from_pretrained(
        model_id, subfolder="text_encoder", device_map="auto", torch_dtype=torch.bfloat16
    )
    return text_encoder, tokenizer


def write_caption_embedding_hdf5(
    output_path: Path,
    caption: str,
    *,
    text_encoder_model_id: str = "Wan-AI/Wan2.1-T2V-14B-Diffusers",
    text_encoder_max_sequence_length: int = 512,
    dataset_name: str = "0",
) -> dict[str, int | str]:
    """Encode one authored caption into the HDF5 format consumed by ArtiFixer.

    The evaluator consumes the stored UMT5 hidden states; an HDF5 caption
    attribute alone is metadata and does not condition the model.
    """
    if text_encoder_max_sequence_length < 1:
        raise ValueError("text_encoder_max_sequence_length must be positive")
    if not dataset_name:
        raise ValueError("dataset_name must not be empty")

    cleaned_caption = prompt_clean(str(caption)).strip()
    if not cleaned_caption:
        raise ValueError("caption must contain non-whitespace text")

    text_encoder, tokenizer = get_text_encoder_and_tokenizer(text_encoder_model_id)
    try:
        text_embedding = generate_text_embedding(
            cleaned_caption,
            text_encoder,
            tokenizer,
            text_encoder_max_sequence_length,
        )
    finally:
        del text_encoder, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if text_embedding.ndim != 2 or text_embedding.shape[1] != 4096:
        raise RuntimeError(
            "Unexpected Wan text embedding shape "
            f"{tuple(text_embedding.shape)}; expected (tokens, 4096). "
            "Use the Wan 2.1 text encoder that matches ArtiFixer inference."
        )
    if text_embedding.shape[0] < 1 or not np.any(text_embedding):
        raise RuntimeError("Text encoder produced an invalid all-zero caption embedding")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp")
    try:
        with h5py.File(tmp_path, "w") as hf:
            dataset = hf.create_dataset(dataset_name, data=text_embedding)
            dataset.attrs["caption"] = cleaned_caption
            dataset.attrs["text_encoder_model_id"] = text_encoder_model_id
            dataset.attrs["text_encoder_max_sequence_length"] = text_encoder_max_sequence_length
        tmp_path.replace(output_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    return {
        "caption": cleaned_caption,
        "dataset_name": dataset_name,
        "num_tokens": int(text_embedding.shape[0]),
        "embedding_dim": int(text_embedding.shape[1]),
    }


@torch.inference_mode()
def generate_caption_hdf5(
    input_path: Path,
    output_path: Path,
    *,
    num_frames: int | None = None,
    trajectory_path: Path | None = None,
    frame_stride: int = 1,
    dataset_fps: int = 60,
    dataset_downsample_factor: int = 4,
    caption_backend: str = "qwen",
    captioning_model_id: str = "Qwen/Qwen3-VL-30B-A3B-Instruct",
    captioning_attn_implementation: str | None = None,
    text_encoder_model_id: str = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
    text_encoder_max_sequence_length: int = 512,
    prompt_template: str | None = None,
    save_prompt_path: Path | None = None,
    check_if_exists: bool = False,
    throw_error_if_exists: bool = False,
    reverse_frames: bool = False,
    revisit: bool = False,
    is_tnt: bool = False,
) -> None:
    input_path = Path(input_path)
    output_path = Path(output_path)
    assert frame_stride >= 1, "frame_stride must be >= 1"
    assert caption_backend in {"qwen", "openai"}, f"Unsupported caption_backend: {caption_backend}"
    if prompt_template is not None and caption_backend != "openai":
        raise ValueError("--prompt_template / prompt_template requires --caption_backend openai")
    if num_frames is not None and num_frames <= 0:
        num_frames = None

    if check_if_exists and output_path.exists():
        message = f"Output path {output_path} already exists"
        if throw_error_if_exists:
            raise RuntimeError(message)
        print(message)
        return

    image_names: list[str] = []
    images: list[np.ndarray] = []
    # Used to caption MipNeRF360-style image directories with an explicit trajectory.
    if trajectory_path is not None:
        with trajectory_path.open() as f:
            trajectory_indices = json.load(f)["permutation"]

        image_paths = sorted(input_path.iterdir())
        for index in tqdm(trajectory_indices):
            image_names.append(image_paths[index].name)
            with Image.open(image_paths[index]) as image:
                images.append(np.array(image.convert("RGB")))
    elif is_tnt:
        for image_path in sorted((input_path / "images").iterdir()):
            image_names.append(image_path.name)
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                images.append(np.array(image.resize((image.width // 4, image.height // 4), Image.LANCZOS)))
    elif input_path.is_dir():
        # Plain image folder (e.g. object_package/anchors) — no transforms.json required.
        image_files = sorted(
            p
            for p in input_path.iterdir()
            if p.is_file()
            and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
            and "_mask" not in p.stem.lower()
        )
        if image_files and not (input_path / "transforms.json").exists():
            for image_path in image_files:
                image_names.append(image_path.name)
                with Image.open(image_path) as image:
                    images.append(np.array(image.convert("RGB")))
        else:
            json_data = load_scene_transforms_from_dir(input_path)
            for frame in json_data["frames"]:
                rel_image_path = downsampled_image_path(frame["file_path"], dataset_downsample_factor)
                image_name = Path(frame["file_path"]).name
                image_names.append(image_name)
                with Image.open(input_path / rel_image_path) as image:
                    images.append(np.array(image.convert("RGB")))
    elif input_path.suffix == ".zip":
        with ZipFile(input_path, "r") as zf:
            json_data, scene_root = load_scene_transforms_from_zip(zf, input_path.stem)
            for frame in json_data["frames"]:
                rel_image_path = downsampled_image_path(frame["file_path"], dataset_downsample_factor)
                image_name = Path(frame["file_path"]).name
                image_names.append(image_name)
                with zf.open(scene_zip_member(scene_root, rel_image_path), "r") as f:
                    with Image.open(BytesIO(f.read())) as image:
                        images.append(np.array(image.convert("RGB")))
    else:
        raise ValueError(f"Unsupported input path: {input_path}")

    image_indices = np.array(list(range(len(images))))
    if reverse_frames:
        images = images[::-1]
        image_names = image_names[::-1]
        image_indices = image_indices[::-1]

    if not images:
        raise ValueError(f"No images found for captioning input {input_path}")
    if num_frames is not None:
        required_frames = 1 + (num_frames - 1) * frame_stride
        if len(images) < required_frames:
            raise ValueError(
                f"Not enough frames in {input_path}: need at least {required_frames} "
                f"for num_frames={num_frames} and frame_stride={frame_stride}, got {len(images)}"
            )

    images = np.stack(images)

    caption_model = None
    processor = None
    if caption_backend == "qwen":
        from transformers import Qwen3VLMoeForConditionalGeneration, Qwen3VLProcessor

        caption_model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
            captioning_model_id,
            dtype="auto",
            device_map="auto",
            attn_implementation=captioning_attn_implementation,
        )
        processor = Qwen3VLProcessor.from_pretrained(captioning_model_id)

    caption_records: list[tuple[str, str, np.ndarray]] = []

    def add_caption_record(dataset_name: str, indices_to_use) -> None:
        indices = np.asarray(list(indices_to_use), dtype=np.int64)
        if len(indices) == 0:
            return
        if caption_backend == "openai":
            caption = generate_caption_openai(images[indices], prompt_template=prompt_template)
        else:
            caption = generate_caption(
                images[indices],
                dataset_fps // frame_stride,
                caption_model,
                processor,
            )
        caption_records.append((dataset_name, caption, image_indices[indices]))

    if num_frames is None:
        indices_to_use = list(range(0, len(images), frame_stride))
        if revisit:
            indices_to_use = indices_to_use + indices_to_use[:-1][::-1]
        add_caption_record(image_names[0], indices_to_use)
    else:
        window_span = 1 + (num_frames - 1) * frame_stride
        for i in tqdm(range(len(images) - window_span + 1)):
            indices_to_use = list(range(i, i + (num_frames * frame_stride), frame_stride))
            if revisit:
                pivot_index = math.ceil(len(indices_to_use) / 2)
                indices_to_use = (
                    indices_to_use[:pivot_index]
                    + indices_to_use[: (pivot_index - (1 if len(indices_to_use) % 2 != 0 else 0))][::-1]
                )

            if len(indices_to_use) != num_frames:
                warnings.warn(
                    f"Skipping caption window for {input_path} at frame {i}: "
                    f"expected {num_frames} frames, got {len(indices_to_use)}",
                    stacklevel=2,
                )
                continue
            add_caption_record(image_names[i], indices_to_use)

    if caption_model is not None:
        del caption_model, processor
        torch.cuda.empty_cache()
        gc.collect()

    if not caption_records:
        return

    if save_prompt_path is not None:
        save_prompt_path = Path(save_prompt_path)
        save_prompt_path.parent.mkdir(parents=True, exist_ok=True)
        # Persist the first (usually only) rewritten caption for inspection / reuse.
        save_prompt_path.write_text(caption_records[0][1].strip() + "\n", encoding="utf-8")
        print(f"Wrote caption text to {save_prompt_path}")

    text_encoder, tokenizer = get_text_encoder_and_tokenizer(text_encoder_model_id)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_file_path = output_path.with_suffix(".tmp")
    with h5py.File(tmp_file_path, "w") as hf:
        for dataset_name, caption, selected_image_indices in caption_records:
            text_embedding = generate_text_embedding(caption, text_encoder, tokenizer, text_encoder_max_sequence_length)
            dataset = hf.create_dataset(dataset_name, data=text_embedding)
            dataset.attrs["caption"] = caption
            dataset.attrs["image_indices"] = selected_image_indices

    tmp_file_path.rename(output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Caption generation script")
    parser.add_argument("--input_path", type=Path, required=True)
    parser.add_argument("--output_path", type=Path, required=True)
    parser.add_argument("--num_frames", type=int, default=None)
    # Used to caption MipNeRF360-style image directories.
    parser.add_argument("--trajectory_path", type=Path, default=None)
    parser.add_argument("--frame_stride", type=int, default=1)
    parser.add_argument("--dataset_fps", type=int, default=60)
    parser.add_argument("--dataset_downsample_factor", type=int, default=4)
    parser.add_argument(
        "--caption_backend",
        choices=("qwen", "openai"),
        default="qwen",
        help="qwen loads a local VLM; openai uses the Responses API with OPENAI_API_KEY/OPENAI_API_BASE/OPENAI_MODEL.",
    )
    parser.add_argument(
        "--prompt_template",
        type=str,
        default=None,
        help="Caption template text for OpenAI rewrite (use with --caption_backend openai). "
        "If omitted with --prompt_template_file/--use_default_vehicle_template, those apply.",
    )
    parser.add_argument(
        "--prompt_template_file",
        type=Path,
        default=None,
        help="Path to a text file containing the caption template (OpenAI only).",
    )
    parser.add_argument(
        "--use_default_vehicle_template",
        action="store_true",
        help="Use DEFAULT_VEHICLE_STUDIO_TEMPLATE with <OBJECT> placeholder (OpenAI only).",
    )
    parser.add_argument(
        "--save_prompt_path",
        type=Path,
        default=None,
        help="Optional path to save the rewritten English caption text before Wan encoding.",
    )
    parser.add_argument("--captioning_model_id", type=str, default="Qwen/Qwen3-VL-30B-A3B-Instruct")
    parser.add_argument("--captioning_attn_implementation", type=str, default=None)
    parser.add_argument("--text_encoder_model_id", default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers", type=str)
    parser.add_argument("--text_encoder_max_sequence_length", default=512, type=int)

    parser.add_argument("--check_if_exists", action="store_true")
    parser.add_argument("--throw_error_if_exists", action="store_true")
    parser.add_argument("--reverse_frames", action="store_true")
    parser.add_argument("--revisit", action="store_true")
    parser.add_argument("--is_tnt", action="store_true")

    args = parser.parse_args()
    if args.frame_stride < 1:
        parser.error("--frame_stride must be >= 1")

    prompt_template = args.prompt_template
    if args.prompt_template_file is not None:
        prompt_template = Path(args.prompt_template_file).read_text(encoding="utf-8")
    elif args.use_default_vehicle_template and not prompt_template:
        prompt_template = DEFAULT_VEHICLE_STUDIO_TEMPLATE
    if prompt_template is not None and args.caption_backend != "openai":
        parser.error("--prompt_template* requires --caption_backend openai")

    generate_caption_hdf5(
        input_path=args.input_path,
        output_path=args.output_path,
        num_frames=args.num_frames,
        trajectory_path=args.trajectory_path,
        frame_stride=args.frame_stride,
        dataset_fps=args.dataset_fps,
        dataset_downsample_factor=args.dataset_downsample_factor,
        caption_backend=args.caption_backend,
        captioning_model_id=args.captioning_model_id,
        captioning_attn_implementation=args.captioning_attn_implementation,
        text_encoder_model_id=args.text_encoder_model_id,
        text_encoder_max_sequence_length=args.text_encoder_max_sequence_length,
        prompt_template=prompt_template,
        save_prompt_path=args.save_prompt_path,
        check_if_exists=args.check_if_exists,
        throw_error_if_exists=args.throw_error_if_exists,
        reverse_frames=args.reverse_frames,
        revisit=args.revisit,
        is_tnt=args.is_tnt,
    )
