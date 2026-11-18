import io
from pathlib import Path

import torch
from fastapi import FastAPI, Query
from fastapi.responses import StreamingResponse
from torchvision.utils import save_image

from helper_lib.generator import generate_samples, langevin_sample
from helper_lib.model import get_model

app = FastAPI()

device = torch.device("cpu")
folder = Path(__file__).resolve().parent

generator, _ = get_model("GAN")
diffusion = get_model("Diffusion")
energy = get_model("Energy")

for model, filename in (
    (generator, "generator.pth"),
    (diffusion, "diffusion.pth"),
    (energy, "energy.pth"),
):
    model.load_state_dict(torch.load(folder / filename, map_location=device, weights_only=True))
    model.eval().requires_grad_(False)


def png(image):
    buffer = io.BytesIO()
    save_image(image, buffer, format="png")
    buffer.seek(0)
    return StreamingResponse(buffer, media_type="image/png")


@app.get("/")
def home():
    return {"message": "MNIST GAN API"}


@app.get("/generate")
def generate():
    with torch.no_grad():
        image = generator(torch.randn(1, 100, device=device))
    low, high = image.amin(), image.amax()
    return png((image - low) / (high - low).clamp_min(1e-5))


@app.get("/generate/diffusion")
def generate_diffusion(steps: int = Query(40, ge=1, le=200)):
    image = generate_samples(diffusion, device, diffusion_steps=steps)
    return png((image + 1) / 2)


@app.get("/generate/energy")
def generate_energy(steps: int = Query(60, ge=1, le=200)):
    initial = torch.rand(1, 3, 32, 32, device=device) * 2 - 1
    image = langevin_sample(energy, initial, steps)
    return png((image + 1) / 2)
