import torch, sys, math, traceback, os, asyncio
import traceback

from fastapi import Request, FastAPI, Response
from pydantic import BaseModel
from typing import Optional
from base64 import b64encode
from io import BytesIO
from pathlib import Path
from diffusers import DiffusionPipeline, FlowMatchEulerDiscreteScheduler
import os
from concurrent.futures import ThreadPoolExecutor

LTG_SCHED_CFG = {
    "base_image_seq_len": 256,
    "base_shift": math.log(3),  # We use shift=3 in distillation
    "invert_sigmas": False,
    "max_image_seq_len": 8192,
    "max_shift": math.log(3),  # We use shift=3 in distillation
    "num_train_timesteps": 1000,
    "shift": 1.0,
    "shift_terminal": None,  # set shift_terminal to None
    "stochastic_sampling": False,
    "time_shift_type": "exponential",
    "use_beta_sigmas": False,
    "use_dynamic_shifting": True,
    "use_exponential_sigmas": False,
    "use_karras_sigmas": False,
}

LTG_SCHED = FlowMatchEulerDiscreteScheduler.from_config(LTG_SCHED_CFG)

ROOT_DIR = Path(__file__).parent
DEV = "cuda"
DTYPE = torch.bfloat16

auth_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
PIPE = None
executor = ThreadPoolExecutor(max_workers=1)

# Generate with different aspect ratios
aspect_ratios = {
    "1:1": (1328, 1328),
    "16:9": (1664, 928),
    "9:16": (928, 1664),
    "4:3": (1472, 1140),
    "3:4": (1140, 1472),
    "3:2": (1584, 1056),
    "2:3": (1056, 1584),
}

class InferenceRequest(BaseModel):
    prompt: str
    neg_prompt: Optional[str] = ""
    aspect_ratio: Optional[str] = "1:1"
    num_inference_steps: Optional[int] = 50
    true_cfg_scale: Optional[float] = 4.0
    seed: Optional[int] = None
    lightning: Optional[bool] = False

def load_model():
    global PIPE
    PIPE = DiffusionPipeline.from_pretrained(
        "Qwen/Qwen-Image",
        torch_dtype=DTYPE,
        use_safetensors=True,
        token=auth_token,
        scheduler=LTG_SCHED,  # inject FlowMatch Euler on load
    ).to(DEV)


def qwen_image_pipe(req: InferenceRequest):
    image = PIPE(
        prompt=req.prompt,
        negative_prompt=req.neg_prompt,
        width=aspect_ratios[req.aspect_ratio][0],
        height=aspect_ratios[req.aspect_ratio][1],
        num_inference_steps=req.num_inference_steps,
        true_cfg_scale=req.true_cfg_scale,
        num_images_per_prompt=1,
        generator= torch.Generator(PIPE.device).manual_seed(req.seed)).images[0]
    return image

app = FastAPI()

@app.on_event("startup")
async def startup_event():
    # Run model loading in a separate thread (non-blocking)
    loop = asyncio.get_event_loop()
    loop.run_in_executor(executor, load_model)


@app.get("/ping")
async def root():
    if PIPE is None:
        return Response(content="Model is not loaded", status_code=204)
    return "OK"

@app.post("/generate")
async def infer(request: Request):
    request = await request.json()
    req = InferenceRequest(**request['input'])
    image = qwen_image_pipe(req)

    buffered = BytesIO()
    image.save(buffered, format="JPEG")
    img_str = b64encode(buffered.getvalue()).decode("utf-8")
    return {"response": f"{img_str}"}

@app.exception_handler(Exception)
async def debug_exception_handler(request: Request, exc: Exception):
    # Get the traceback from the current exception
    exc_type, exc_value, exc_tb = sys.exc_info()

    # Format the traceback to a string
    formatted_traceback = "".join(
        traceback.format_exception(exc_type, exc_value, exc_tb)
    )

    # Return it as a response with a 500 status code
    return Response(content=formatted_traceback, media_type="text/plain", status_code=500)
