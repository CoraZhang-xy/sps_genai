from pathlib import Path
import argparse
import csv
import json
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torchvision.utils import save_image

from app.helper_lib.model import get_model
from app.helper_lib.energy import EBM, generate_samples
from app.helper_lib.trainer import train_energy, train_diffusion

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['ebm', 'diffusion', 'both'], default='both')
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--sampling-steps', type=int, default=60)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.sampling_steps, args.threads) < 1:
        parser.error('epochs, batch size, sampling steps, and threads must be positive')
    torch.set_num_threads(args.threads)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    device = (torch.device('cuda' if torch.cuda.is_available() else
                           'mps' if torch.backends.mps.is_available() else 'cpu')
              if args.device == 'auto' else torch.device(args.device))
    (ROOT / 'results').mkdir(exist_ok=True)
    print('Device:', device, flush=True)
    names = ['ebm', 'diffusion'] if args.model == 'both' else [args.model]
    for name in names:
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        start = time.time()
        image_size = 32
        transform = [transforms.Resize((image_size, image_size)), transforms.ToTensor()]
        if name == 'ebm':
            transform.append(transforms.Normalize([0.5] * 3, [0.5] * 3))
        dataset = datasets.CIFAR10(ROOT / 'data', train=True, download=True,
                                   transform=transforms.Compose(transform))
        # I reserve part of the training split for validation.
        train_data, val_data = random_split(dataset, [45000, 5000],
                                            generator=torch.Generator().manual_seed(0))
        train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                                  generator=torch.Generator().manual_seed(0), num_workers=0)
        val_loader = DataLoader(val_data, batch_size=args.batch_size, num_workers=0)
        model = get_model(name).to(device)
        if name == 'ebm':
            model = EBM(model, alpha=0.1, steps=args.sampling_steps,
                        step_size=10.0, noise=0.005, device=device)
            optimizer = torch.optim.Adam(model.model.parameters(), lr=1e-4)
            history = train_energy(model, train_loader, val_loader, optimizer,
                                   device, args.epochs, ROOT / 'app/cifar10_ebm.pth')
            initial = torch.rand(25, 3, 32, 32, device=device) * 2 - 1
            samples = (generate_samples(model.model, initial, 256, 10.0, 0.005) + 1) / 2
        else:
            # I standardize RGB channels before adding Gaussian noise.
            pixels = dataset.data[train_data.indices].astype(np.float32) / 255.0
            mean = torch.tensor(pixels.mean(axis=(0, 1, 2)), device=device).view(1, 3, 1, 1)
            std = torch.tensor(pixels.std(axis=(0, 1, 2)), device=device).view(1, 3, 1, 1)
            del pixels
            model.set_normalizer(mean, std)
            optimizer = torch.optim.Adam(model.network.parameters(), lr=1e-4)
            history = train_diffusion(model, train_loader, val_loader, optimizer,
                                      nn.MSELoss(), device, args.epochs,
                                      ROOT / 'app/cifar10_diffusion.pth')
            samples = model.generate(25, 100, image_size=32)
        save_image(samples.cpu(), ROOT / 'results' / f'{name}_samples.png', nrow=5)
        with open(ROOT / 'results' / f'{name}_history.csv', 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=history[0].keys())
            writer.writeheader()
            writer.writerows(history)
        summary = dict(model=name, epochs=args.epochs, train_images=45000,
                       validation_images=5000, image_size=image_size, batch_size=args.batch_size,
                       device=str(device), seconds=round(time.time()-start, 2), seed=0,
                       learning_rate=1e-4, final_metrics=history[-1])
        if name == 'ebm':
            summary.update(langevin_steps=args.sampling_steps, step_size=10.0,
                           noise_std=0.005, alpha=0.1)
        else:
            summary.update(schedule='offset_cosine', loss='MSE', ema_decay=0.8)
        (ROOT / 'results' / f'{name}_run.json').write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
