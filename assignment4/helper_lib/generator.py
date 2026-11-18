import math

import torch


def diffusion_schedule(times):
    start = math.acos(0.95)
    end = math.acos(0.02)
    angles = start + times * (end - start)
    return angles.sin(), angles.cos()


@torch.no_grad()
def generate_samples(model, device, num_samples=1, diffusion_steps=40):
    images = torch.randn(num_samples, 3, 32, 32, device=device)
    for step in range(diffusion_steps):
        time = torch.full((num_samples, 1, 1, 1), 1 - step / diffusion_steps, device=device)
        noise_rate, signal_rate = diffusion_schedule(time)
        noise = model(images, noise_rate.square())
        clean = (images - noise_rate * noise) / signal_rate
        next_noise, next_signal = diffusion_schedule(time - 1 / diffusion_steps)
        images = next_signal * clean + next_noise * noise
    return clean.clamp(-1, 1)


@torch.enable_grad()
def langevin_sample(model, images, steps, step_size=10.0, noise_std=0.005):
    for _ in range(steps):
        with torch.no_grad():
            images = (images + noise_std * torch.randn_like(images)).clamp(-1, 1)
        images.requires_grad_(True)
        gradient, = torch.autograd.grad(model(images).sum(), images)
        with torch.no_grad():
            images = (images - step_size * gradient.clamp(-0.03, 0.03)).clamp(-1, 1)
    return images
