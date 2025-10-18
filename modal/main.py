from io import BytesIO
from pathlib import Path
import time

import modal

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04",
        add_python="3.12",
    )
    .entrypoint([])  # remove verbose logging by base image on entry
    .apt_install("git")
    .uv_pip_install(
        "accelerate~=1.8.1",
        f"git+https://github.com/huggingface/diffusers",
        "huggingface-hub[hf-transfer]",
        "Pillow~=11.2.1",
        "safetensors~=0.5.3",
        "transformers~=4.53.0",
        "torch==2.7.1",
        extra_options="--index-strategy unsafe-best-match",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
)

MODEL_NAME = "Qwen/Qwen-Image"

CACHE_DIR = Path("/cache")
cache_volume = modal.Volume.from_name("hf-hub-cache", create_if_missing=True)
volumes = {CACHE_DIR: cache_volume}

secrets = [modal.Secret.from_name("huggingface-secret")]


image = image.env(
    {
        "HF_HUB_ENABLE_HF_TRANSFER": "1",  # Allows faster model downloads
        "HF_HOME": str(CACHE_DIR),  # Points the Hugging Face cache to a Volume
    }
)

app = modal.App("example-text-to-image")

with image.imports():
    import torch
    from diffusers import DiffusionPipeline
    from diffusers.utils import load_image
    from PIL import Image

@app.cls(
    image=image, gpu="h100", volumes=volumes, secrets=secrets, scaledown_window=240
)
class Model:
    @modal.enter()
    def enter(self):
        print(f"Downloading {MODEL_NAME} if necessary...")

        dtype = torch.bfloat16

        self.seed = 42
        self.device = "cuda"

        self.pipe = DiffusionPipeline.from_pretrained(
            MODEL_NAME,
            torch_dtype=dtype,
            cache_dir=CACHE_DIR,
        ).to(self.device)

    @modal.method()
    def inference(
        self,
        prompt: str,
    ) -> bytes:

        image = self.pipe(
            prompt=prompt,
            negative_prompt="",
            width=1664,
            height=928,
            num_inference_steps=50,
            true_cfg_scale=4.0,
            generator=torch.Generator(device="cuda").manual_seed(self.seed),
            output_type="pil"
        ).images[0]

        byte_stream = BytesIO()
        image.save(byte_stream, format="PNG")
        image_bytes = byte_stream.getvalue()

        return image_bytes
    
@app.local_entrypoint()
def main(
    output_path=Path("output.png"),
    prompt: str = "A cute dog wizard inspired by Gandalf from Lord of the Rings, featuring detailed fantasy elements in Studio Ghibli style",
):
    print(f"🎨 editing image with prompt '{prompt}'")
    start_time = time.time()
    output_image_bytes = Model().inference.remote(prompt)
    end_time = time.time()
    
    execution_time = end_time - start_time
    print(f"Generation completed in {execution_time:.3f} seconds")

    if isinstance(output_path, str):
        output_path = Path(output_path)

    print(f"🎨 saving output image to {output_path}")
    output_path.write_bytes(output_image_bytes)
    end2_time = time.time()
    execution_time2 = end2_time - end_time
    print(f"Writing completed in {execution_time2:.3f} seconds")