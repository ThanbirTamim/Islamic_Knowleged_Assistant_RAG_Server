from diffusers import StableDiffusionPipeline
import torch

print("Loading Stable Diffusion model...")

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5"
)

pipe = pipe.to("cpu")

prompt = input("Enter image prompt: ")

image = pipe(prompt).images[0]

image.save("generated_image.png")

print("Image saved as generated_image.png")

# uvicorn api:app --host 0.0.0.0 --port 8000
# source /Users/sheikhthanbiralam/Documents/WorkingDir/RAG_Server/venv/bin/activate
# ngrok http 8000
# uvicorn api:app --host 0.0.0.0 --port 8000 --workers 3
# python rag.py query
# brew install ngrok/ngrok/ngrok
# ngrok config add-authtoken 3ASmWP8gxuqcIAhrXKY7rQSJCBy_7pYH2tWKAQQuFHGNGsi6E
# python generate_image.py
#                                                                                                                                                                                                   