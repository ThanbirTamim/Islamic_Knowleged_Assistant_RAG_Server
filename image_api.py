from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.staticfiles import StaticFiles

from diffusers import StableDiffusionPipeline
import torch
import base64
from io import BytesIO

app = FastAPI()

# serve HTML files
app.mount("/", StaticFiles(directory="static", html=True), name="static")


print("Loading Stable Diffusion model...")

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float32
)

pipe = pipe.to("cpu")


class Prompt(BaseModel):
    prompt: str


@app.post("/generate-image")
def generate_image(data: Prompt):

    image = pipe(data.prompt).images[0]

    buffer = BytesIO()
    image.save(buffer, format="PNG")

    img_str = base64.b64encode(buffer.getvalue()).decode()

    return {"image": img_str}