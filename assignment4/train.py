import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from helper_lib.model import get_model
from helper_lib.trainer import train_diffusion, train_energy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=['diffusion', 'energy'])
    parser.add_argument('--data', default='./data')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--energy-steps', type=int, default=8)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.epochs < 1 or not 1 <= args.batch_size <= 2048 or args.energy_steps < 1:
        parser.error('Use positive epochs and steps, and a batch size between 1 and 2048.')

    torch.manual_seed(42)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    dataset = datasets.CIFAR10(args.data, train=True, download=True, transform=transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    model = get_model(args.model.capitalize()).to(args.device)
    if args.model == 'diffusion':
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        model = train_diffusion(model, loader, nn.MSELoss(), optimizer, args.device, args.epochs)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, betas=(0.0, 0.999))
        model = train_energy(model, loader, optimizer, args.device, args.epochs, args.energy_steps)

    path = Path(__file__).resolve().parent / f'{args.model}.pth'
    torch.save(model.cpu().state_dict(), path)


if __name__ == '__main__':
    main()
