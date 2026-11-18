from pathlib import Path
import torch
from .helper_lib.model import get_model
from .helper_lib.energy import generate_samples

ROOT = Path(__file__).resolve().parent


def load_image_model(name):
    path = ROOT / f'cifar10_{name}.pth'
    if not path.is_file():
        raise FileNotFoundError(f'Run python train_assignment4.py --model {name} first.')
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = get_model(name)
    if name == 'ebm':
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.network.load_state_dict(checkpoint['model_state_dict'])
        model.ema_network.load_state_dict(checkpoint['ema_model_state_dict'])
        model.set_normalizer(checkpoint['normalizer_mean'], checkpoint['normalizer_std'])
    model.eval()
    return model


def generate_energy_images(model, num_samples, steps):
    initial = torch.rand(num_samples, 3, 32, 32) * 2 - 1
    # I keep input gradients enabled for Langevin sampling.
    with torch.enable_grad():
        images = generate_samples(model, initial, steps, 10.0, 0.005)
    return ((images + 1) / 2).clamp(0, 1)
