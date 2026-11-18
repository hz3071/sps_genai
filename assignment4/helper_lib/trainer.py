import copy

import torch

from .generator import diffusion_schedule, langevin_sample


def train_diffusion(model, data_loader, criterion, optimizer, device='cpu', epochs=10):
    model.train()
    ema = copy.deepcopy(model).eval()
    for epoch in range(epochs):
        total = 0
        for images, _ in data_loader:
            images = images.to(device)
            noises = torch.randn_like(images)
            times = torch.rand(images.size(0), 1, 1, 1, device=device)
            noise_rate, signal_rate = diffusion_schedule(times)
            prediction = model(signal_rate * images + noise_rate * noises, noise_rate.square())
            loss = criterion(prediction, noises)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                for average, param in zip(ema.parameters(), model.parameters()):
                    average.lerp_(param, 0.01)
            total += loss.item()
        print(f"Diffusion {epoch + 1}/{epochs}: {total / len(data_loader):.4f}", flush=True)
    return ema


def train_energy(model, data_loader, optimizer, device='cpu', epochs=10, steps=8):
    model.train()
    buffer = torch.rand(2048, 3, 32, 32, device=device) * 2 - 1
    for epoch in range(epochs):
        total = 0
        for real, _ in data_loader:
            real = real.to(device)
            real = (real + 0.005 * torch.randn_like(real)).clamp(-1, 1)
            batch_size = real.size(0)
            indices = torch.randperm(len(buffer), device=device)[:batch_size]
            initial = buffer[indices]
            fresh = max(1, batch_size // 20)
            initial[:fresh].uniform_(-1, 1)
            fake = langevin_sample(model, initial, steps)
            buffer[indices] = fake

            real_energy = model(real)
            fake_energy = model(fake)
            loss = real_energy.mean() - fake_energy.mean()
            loss = loss + 0.1 * (real_energy.square().mean() + fake_energy.square().mean())
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            optimizer.step()
            total += loss.item()
        print(f"Energy {epoch + 1}/{epochs}: {total / len(data_loader):.4f}", flush=True)
    return model
