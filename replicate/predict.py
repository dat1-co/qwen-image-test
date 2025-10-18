from cog import BasePredictor, Input
import os, math
from io import BytesIO
from base64 import b64encode
import torch
from PIL import Image
from typing import Optional
from diffusers import DiffusionPipeline, FlowMatchEulerDiscreteScheduler

LTG_SCHED_CFG = {  # your config unchanged
    "base_image_seq_len": 256,
    "base_shift": math.log(3),
    "invert_sigmas": False,
    "max_image_seq_len": 8192,
    "max_shift": math.log(3),
    "num_train_timesteps": 1000,
    "shift": 1.0,
    "shift_terminal": None,
    "stochastic_sampling": False,
    "time_shift_type": "exponential",
    "use_beta_sigmas": False,
    "use_dynamic_shifting": True,
    "use_exponential_sigmas": False,
    "use_karras_sigmas": False,
}
LTG_SCHED = FlowMatchEulerDiscreteScheduler.from_config(LTG_SCHED_CFG)

DTYPE = torch.bfloat16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ASPECT_RATIOS = {
    "1:1": (1328, 1328),
    "16:9": (1664, 928),
    "9:16": (928, 1664),
    "4:3": (1472, 1140),
    "3:4": (1140, 1472),
    "3:2": (1584, 1056),
    "2:3": (1056, 1584),
}

DEFAULT_MODEL_ID = "Qwen/Qwen-Image"

class Predictor(BasePredictor):
    def setup(self) -> None:
        self.pipe = None
        self.current_model_id = None

    def _ensure_pipe(
            self,
            model_id: str,
            use_ltg_scheduler: bool = True,  # Qwen docs show FlowMatch Euler
            variant: Optional[str] = None,
    ) -> None:
        if self.pipe is not None and self.current_model_id == model_id:
            if use_ltg_scheduler:
                try:
                    self.pipe.scheduler = LTG_SCHED
                except Exception:
                    pass
            return

        auth_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

        self.pipe = DiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=DTYPE,
            use_safetensors=True,
            variant=variant,
            token=auth_token,
            scheduler=LTG_SCHED,  # inject FlowMatch Euler on load
        ).to(DEVICE)

        self.current_model_id = model_id

    def predict(
            self,
            input: str = Input(description="Prompt"),
            neg_input: str = Input(
                description="Negative prompt (non-empty enables CFG for QwenImage)",
                default=" "  # Qwen docs: even a single space is fine
            ),
            aspect_ratio: str = Input(
                description="Aspect ratio of the image",
                choices=list(ASPECT_RATIOS.keys()),
                default="1:1"
            ),
            num_inference_steps: int = Input(description="Denoising steps", default=50),
            true_cfg_scale: float = Input(description="True CFG scale", default=4.0),
            seed: int = Input(description="Random seed", default=42),
            model_id: str = Input(description="HF model id", default=DEFAULT_MODEL_ID),
            variant: str = Input(description="Optional model variant", default=None),
            use_ltg_scheduler: bool = Input(description="Use FlowMatch Euler scheduler", default=True),
    ) -> str:
        self._ensure_pipe(model_id=model_id, use_ltg_scheduler=use_ltg_scheduler, variant=variant)

        width, height = ASPECT_RATIOS[aspect_ratio]
        generator = torch.Generator(device=getattr(self.pipe, "device", DEVICE)).manual_seed(seed)

        out = self.pipe(
            prompt=input,
            negative_prompt=neg_input,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            true_cfg_scale=true_cfg_scale,
            num_images_per_prompt=1,
            generator=generator,
        )
        image: Image.Image = out.images[0]
        buf = BytesIO()
        image.save(buf, format="JPEG")
        return b64encode(buf.getvalue()).decode("utf-8")
