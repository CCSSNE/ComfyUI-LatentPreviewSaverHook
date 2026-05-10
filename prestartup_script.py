# -*- coding: utf-8 -*-
import logging
import os
import threading
import time

import latent_preview
from PIL import Image


_LOCK = threading.Lock()
_STATE = {
    "patched": False,
    "session_index": 0,
}
RESIZE_PREVIEW_TO_SAMPLER_RESOLUTION = True
RESIZE_PREVIEW_RESAMPLE = getattr(Image, "Resampling", Image).LANCZOS


def _next_session_id():
    with _LOCK:
        _STATE["session_index"] += 1
        return _STATE["session_index"]


def _get_sampler_resolution(model, x0):
    if not RESIZE_PREVIEW_TO_SAMPLER_RESOLUTION:
        return None
    if x0 is None or x0.ndim < 4:
        return None

    latent_format = getattr(getattr(model, "model", None), "latent_format", None)
    downscale_ratio = getattr(latent_format, "spacial_downscale_ratio", None)
    if not isinstance(downscale_ratio, int) or downscale_ratio <= 0:
        return None

    return (x0.shape[-1] * downscale_ratio, x0.shape[-2] * downscale_ratio)


def _save_preview_image(preview_tuple, step, total_steps, session_id, target_size=None):
    if not preview_tuple:
        return

    preview_format, preview_image, _ = preview_tuple
    if target_size and preview_image.size != target_size:
        preview_image = preview_image.resize(target_size, RESIZE_PREVIEW_RESAMPLE)
    extension = str(preview_format or "JPEG").lower()
    if extension == "jpeg":
        extension = "jpg"

    filename = "latent_preview_{timestamp}_s{session_id:04d}_step{step:04d}of{total_steps:04d}.{extension}".format(
        timestamp=time.strftime("%Y%m%d_%H%M%S"),
        session_id=session_id,
        step=step,
        total_steps=total_steps,
        extension=extension,
    )
    output_dir = os.path.join(os.getcwd(), "output")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, filename)
    preview_image.save(output_path, format=preview_format)


def _install_patch():
    with _LOCK:
        if _STATE["patched"]:
            return

        def patched_prepare_callback(model, steps, x0_output_dict=None):
            session_id = _next_session_id()
            preview_format = "JPEG"
            if preview_format not in ["JPEG", "PNG"]:
                preview_format = "JPEG"

            previewer = latent_preview.get_previewer(model.load_device, model.model.latent_format)
            pbar = latent_preview.comfy.utils.ProgressBar(steps)

            def patched_callback(step, x0, x, total_steps):
                preview_tuple = None
                if x0_output_dict is not None:
                    x0_output_dict["x0"] = x0

                if previewer:
                    preview_tuple = previewer.decode_latent_to_preview_image(preview_format, x0)
                    target_size = _get_sampler_resolution(model, x0)
                    try:
                        _save_preview_image(preview_tuple, step + 1, total_steps, session_id, target_size=target_size)
                    except Exception:
                        logging.exception("Latent preview saver hook failed to save preview image.")

                pbar.update_absolute(step + 1, total_steps, preview_tuple)

            return patched_callback

        latent_preview.prepare_callback = patched_prepare_callback
        _STATE["patched"] = True
        logging.info("Latent preview saver hook installed. Preview images will be saved to: %s", os.getcwd())


_install_patch()
