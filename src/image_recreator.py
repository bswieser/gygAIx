"""
Diffusion Prompt Style-Modifier & Multi-Backend Image Recreation Engine.

Lets Studio users test-recreate any extracted artwork block either:
  1. Verbatim — sending the block's `diffusion_prompt` directly to a diffusion model
  2. Prompt Mod — rewriting the style/medium (e.g., "line art -> photorealistic") via
     the LAN LLM (`gemma4:latest`, `think=False`) while keeping every subject, pose,
     prop, and composition detail intact, then sending to a diffusion backend.

Supported image-generation backends:
  - `ollama`  : POST {url}/api/generate (`x/flux2-klein:latest`, `x/z-image-turbo:latest`, etc.)
  - `openai`  : POST {url}/v1/images/generations (LocalAI, sd.cpp, LiteLLM, vLLM-Omni, OpenAI)
  - `a1111`   : POST {url}/sdapi/v1/txt2img (Automatic1111, Forge, SD.Next)
  - `comfyui` : POST {url}/prompt + poll /history + fetch /view
"""

from __future__ import annotations

import base64
import io
import json
import random
import re
import time
from typing import Any, Optional

import requests
from PIL import Image

from src.book_cursor import OllamaClient

DEFAULT_IMAGE_MODEL = "x/flux2-klein:latest"

STYLE_MOD_PRESETS: list[dict[str, str]] = [
    {
        "id": "photorealistic",
        "label": "Line Art -> Photorealistic",
        "instruction": "Convert from black-and-white line art / vintage illustration into a photorealistic 35mm dark fantasy film still, shot on ARRI Alexa with natural dramatic lighting, realistic skin textures, weathered steel/leather/fabric materials, shallow depth of field.",
    },
    {
        "id": "oil_painting",
        "label": "1970s Fantasy Oil Painting",
        "instruction": "Convert into a richly textured 1970s classic fantasy oil painting on canvas in the tradition of Frank Frazetta and Jeff Easley, lush dramatic brushwork, warm chiaroscuro lighting, rich jewel-and-earth color palette.",
    },
    {
        "id": "ink_watercolor",
        "label": "Modern Ink & Watercolor",
        "instruction": "Convert into a crisp modern pen-and-ink illustration with vibrant translucent watercolor washes on cold-press textured watercolor paper, refined linework and luminous color accents.",
    },
    {
        "id": "miniature_diorama",
        "label": "Tabletop Miniature Diorama",
        "instruction": "Convert into a macro photograph of hand-painted 28mm pewter tabletop RPG miniatures set on a sculpted dungeon diorama base, studio softbox lighting, subtle tilt-shift depth of field.",
    },
    {
        "id": "dark_concept",
        "label": "Dark Fantasy Concept Art",
        "instruction": "Convert into high-detail digital dark fantasy concept art suitable for a AAA RPG artbook, painterly volumetric lighting, atmospheric dust and embers, rich material rendering.",
    },
]


class ImageGenError(RuntimeError):
    """Raised when an image generation backend rejects or fails a request."""

    def __init__(self, message: str, *, status_code: int = 502, hint: str = ""):
        super().__init__(message)
        self.status_code = status_code
        self.hint = hint


def extract_block_diffusion_prompt(block: dict[str, Any]) -> str:
    """Extracts the cleanest diffusion-ready prompt from a decoded artwork block."""
    if not isinstance(block, dict):
        return ""
    dp = str(block.get("diffusion_prompt") or "").strip()
    if dp:
        return dp
    sv = block.get("structured_visual")
    if isinstance(sv, dict):
        sv_dp = str(sv.get("diffusion_prompt") or "").strip()
        if sv_dp:
            return sv_dp
    content = str(block.get("content") or "")
    m = re.search(r">\s*\*\*Diffusion Prompt:\*\*\s*(.+)", content, flags=re.I)
    if m:
        return m.group(1).strip()
    desc = str(block.get("description") or "").strip()
    if desc:
        return desc
    # Strip markdown image syntax if nothing else exists
    cleaned = re.sub(r"!\[(.*?)\]\([^)]+\)", r"\1", content).strip()
    return cleaned


def modify_diffusion_prompt(
    base_prompt: str,
    modification: str,
    client: OllamaClient,
    model: str = "gemma4:latest",
) -> str:
    """
    Uses a fast text-only LLM call (`think=False`) to apply a style/medium modification
    (e.g. 'line art -> photorealistic') to a base diffusion prompt without altering subjects,
    poses, clothing, weapons, counts, or scene composition.
    """
    base = (base_prompt or "").strip()
    mod = (modification or "").strip()
    if not base or not mod:
        return base

    prompt = (
        "You are an expert prompt engineer for Flux / Stable Diffusion image generation models.\n"
        "Rewrite the BASE DIFFUSION PROMPT to apply the requested STYLE / PROMPT MODIFICATION.\n\n"
        "STRICT RULES:\n"
        "1. Preserve EVERY subject, character count, physical appearance, facial expression, pose, limb position, "
        "clothing, armor, weapon, prop, spatial layout, and setting detail from the base prompt.\n"
        "2. Replace contradictory art-medium/rendering cues (for example, if converting 'black and white pen-and-ink "
        "line art with cross-hatching' to 'photorealistic', remove all pen-and-ink/hatching/paper references and "
        "replace them with matching photorealistic photography, lighting, lens, and material cues).\n"
        "3. Keep the output cohesive, vivid, concrete, and 90-180 words long.\n"
        "4. Output ONLY the final rewritten diffusion prompt text — no headings, no quotes, no commentary.\n\n"
        f"STYLE / PROMPT MODIFICATION:\n{mod}\n\n"
        f"BASE DIFFUSION PROMPT:\n{base}"
    )
    out = client.chat(
        model=model,
        prompt=prompt,
        images_b64=None,
        temperature=0.2,
        num_ctx=4096,
        num_predict=512,
        think=False,
    )
    cleaned = re.sub(r"<think>.*?</think>", "", out or "", flags=re.S | re.I).strip()
    cleaned = cleaned.strip().strip('"').strip("'").strip()
    return cleaned or base


def _decode_image_b64(b64_str: str) -> bytes:
    raw = (b64_str or "").strip()
    if "," in raw and raw.lower().startswith("data:image"):
        raw = raw.split(",", 1)[1]
    img_bytes = base64.b64decode(raw)
    # Validate & normalize to PNG
    with Image.open(io.BytesIO(img_bytes)) as im:
        buf = io.BytesIO()
        im.convert("RGB").save(buf, format="PNG")
        return buf.getvalue()


def generate_recreation_image(
    prompt: str,
    *,
    backend: str = "ollama",
    base_url: str = "http://192.168.0.9:11434",
    model: str = DEFAULT_IMAGE_MODEL,
    width: int = 768,
    height: int = 768,
    steps: Optional[int] = None,
    seed: Optional[int] = None,
    negative_prompt: str = "",
    api_key: str = "",
    timeout_s: int = 180,
) -> tuple[bytes, dict[str, Any]]:
    """
    Calls the chosen diffusion backend and returns `(png_bytes, meta_dict)`.
    Raises `ImageGenError` with actionable diagnostics on failure.
    """
    prompt_clean = (prompt or "").strip()
    if not prompt_clean:
        raise ImageGenError("Diffusion prompt is empty.", status_code=400)

    backend_norm = (backend or "ollama").strip().lower()
    url_root = (base_url or "").strip().rstrip("/")
    if not url_root:
        raise ImageGenError("Image backend URL is required.", status_code=400)

    w = max(256, min(1536, int(width or 768)))
    h = max(256, min(1536, int(height or 768)))
    used_seed = int(seed) if seed is not None else random.randint(1, 2_147_483_647)

    # 1. Ollama experimental native image-gen (`/api/generate`)
    if backend_norm == "ollama":
        payload: dict[str, Any] = {
            "model": model or DEFAULT_IMAGE_MODEL,
            "prompt": prompt_clean,
            "stream": False,
            "width": w,
            "height": h,
            "options": {"seed": used_seed},
        }
        if steps:
            payload["steps"] = int(steps)
        try:
            resp = requests.post(f"{url_root}/api/generate", json=payload, timeout=timeout_s)
        except Exception as e:
            raise ImageGenError(f"Could not reach Ollama at {url_root}: {e}", status_code=503)

        if resp.status_code >= 400:
            err_txt = resp.text[:400]
            try:
                err_txt = resp.json().get("error", err_txt)
            except Exception:
                pass
            hint = ""
            if "not currently supported" in err_txt.lower():
                hint = (
                    "This Ollama build (e.g. stock 0.40.x on Windows/Linux) disabled native image generation "
                    "even when x/flux2-klein or x/z-image-turbo is pulled. Switch Backend to "
                    "'OpenAI-Compatible (/v1/images/generations)' (LocalAI / sd.cpp / LiteLLM), "
                    "'A1111 / Forge', or 'ComfyUI' — or copy the prompt directly!"
                )
            raise ImageGenError(f"Ollama ({resp.status_code}): {err_txt}", status_code=resp.status_code, hint=hint)

        data = resp.json()
        b64 = data.get("image") or ((data.get("images") or [None])[0])
        if not b64:
            raise ImageGenError(
                "Ollama responded 200 OK but returned no `image` base64 field.",
                status_code=502,
                hint="Verify the selected model is an image-generation model supported by this Ollama build.",
            )
        return _decode_image_b64(b64), {
            "backend": "ollama",
            "model": model or DEFAULT_IMAGE_MODEL,
            "width": w,
            "height": h,
            "seed": used_seed,
        }

    # 2. OpenAI-Compatible `/v1/images/generations` (LocalAI, sd.cpp, LiteLLM, vLLM-Omni, OpenAI)
    if backend_norm == "openai":
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key.strip()}"
        endpoint = url_root if url_root.endswith("/images/generations") else f"{url_root}/v1/images/generations"
        payload = {
            "model": model or "flux2-klein",
            "prompt": prompt_clean,
            "n": 1,
            "size": f"{w}x{h}",
            "response_format": "b64_json",
        }
        try:
            resp = requests.post(endpoint, json=payload, headers=headers, timeout=timeout_s)
        except Exception as e:
            raise ImageGenError(f"Could not reach OpenAI-compatible endpoint {endpoint}: {e}", status_code=503)
        if resp.status_code >= 400:
            raise ImageGenError(f"OpenAI-compatible API ({resp.status_code}): {resp.text[:350]}", status_code=resp.status_code)
        data = resp.json()
        item = (data.get("data") or [{}])[0]
        if item.get("b64_json"):
            img_bytes = _decode_image_b64(item["b64_json"])
        elif item.get("url"):
            r_img = requests.get(item["url"], timeout=60)
            r_img.raise_for_status()
            with Image.open(io.BytesIO(r_img.content)) as im:
                buf = io.BytesIO()
                im.convert("RGB").save(buf, format="PNG")
                img_bytes = buf.getvalue()
        else:
            raise ImageGenError("OpenAI-compatible API returned neither `b64_json` nor `url`.", status_code=502)
        return img_bytes, {
            "backend": "openai",
            "model": model or "flux2-klein",
            "width": w,
            "height": h,
            "seed": used_seed,
        }

    # 3. Draw Things / Automatic1111 / Forge / SD.Next (`/sdapi/v1/txt2img`)
    if backend_norm == "a1111":
        payload = {
            "prompt": prompt_clean,
            "negative_prompt": negative_prompt or "",
            "width": w,
            "height": h,
            "seed": used_seed,
        }
        # Only override `steps` when explicitly specified so distilled models (e.g. 4-step FLUX.2 Klein in Draw Things) keep their native step count
        if steps:
            payload["steps"] = int(steps)
        if model:
            payload["override_settings"] = {"sd_model_checkpoint": model}

        active_model = model or "active"
        if not model:
            try:
                r_info = requests.get(f"{url_root}/", timeout=3)
                if r_info.status_code == 200:
                    info = r_info.json()
                    if isinstance(info, dict) and info.get("model"):
                        active_model = str(info["model"])
            except Exception:
                pass

        try:
            resp = requests.post(f"{url_root}/sdapi/v1/txt2img", json=payload, timeout=timeout_s)
        except Exception as e:
            raise ImageGenError(f"Could not reach Draw Things / A1111 at {url_root}: {e}", status_code=503)
        if resp.status_code >= 400:
            raise ImageGenError(f"Draw Things / A1111 ({resp.status_code}): {resp.text[:350]}", status_code=resp.status_code)
        data = resp.json()
        imgs = data.get("images") or []
        if not imgs:
            raise ImageGenError("Draw Things / A1111 returned no images.", status_code=502)
        return _decode_image_b64(imgs[0]), {
            "backend": "a1111",
            "model": active_model,
            "width": w,
            "height": h,
            "seed": used_seed,
        }

    # 4. ComfyUI (`/prompt` -> poll `/history/{id}` -> `/view`)
    if backend_norm == "comfyui":
        ckpt = model or "flux1-schnell-fp8.safetensors"
        workflow = {
            "3": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": used_seed,
                    "steps": int(steps or 20),
                    "cfg": 6.5,
                    "sampler_name": "euler",
                    "scheduler": "normal",
                    "denoise": 1.0,
                    "model": ["4", 0],
                    "positive": ["6", 0],
                    "negative": ["7", 0],
                    "latent_image": ["5", 0],
                },
            },
            "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
            "5": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
            "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt_clean, "clip": ["4", 1]}},
            "7": {"class_type": "CLIPTextEncode", "inputs": {"text": negative_prompt or "blurry, low quality", "clip": ["4", 1]}},
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
            "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "gygaix_recreate", "images": ["8", 0]}},
        }
        try:
            r_sub = requests.post(f"{url_root}/prompt", json={"prompt": workflow}, timeout=30)
        except Exception as e:
            raise ImageGenError(f"Could not reach ComfyUI at {url_root}: {e}", status_code=503)
        if r_sub.status_code >= 400:
            raise ImageGenError(
                f"ComfyUI ({r_sub.status_code}): {r_sub.text[:350]}",
                status_code=r_sub.status_code,
                hint="Check that the checkpoint filename matches a model in ComfyUI's checkpoints folder.",
            )
        pid = r_sub.json().get("prompt_id")
        if not pid:
            raise ImageGenError("ComfyUI did not return a prompt_id.", status_code=502)

        deadline = time.time() + timeout_s
        img_info = None
        while time.time() < deadline:
            time.sleep(1.0)
            rh = requests.get(f"{url_root}/history/{pid}", timeout=15)
            if rh.status_code == 200:
                hist = rh.json().get(pid) or {}
                outputs = hist.get("outputs") or {}
                for node_out in outputs.values():
                    if node_out.get("images"):
                        img_info = node_out["images"][0]
                        break
                if img_info:
                    break
        if not img_info:
            raise ImageGenError("Timed out waiting for ComfyUI output image.", status_code=504)

        rv = requests.get(
            f"{url_root}/view",
            params={
                "filename": img_info["filename"],
                "subfolder": img_info.get("subfolder", ""),
                "type": img_info.get("type", "output"),
            },
            timeout=30,
        )
        rv.raise_for_status()
        with Image.open(io.BytesIO(rv.content)) as im:
            buf = io.BytesIO()
            im.convert("RGB").save(buf, format="PNG")
            return buf.getvalue(), {
                "backend": "comfyui",
                "model": ckpt,
                "width": w,
                "height": h,
                "seed": used_seed,
            }

    raise ImageGenError(f"Unsupported image backend: {backend}", status_code=400)
