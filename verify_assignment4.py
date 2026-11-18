from io import BytesIO
from pathlib import Path
import json
import torch
from PIL import Image
from fastapi.testclient import TestClient
from app.helper_lib.model import get_model
from app.helper_lib.energy import generate_samples
from app.helper_lib.diffusion import offset_cosine_diffusion_schedule


def main():
    torch.set_num_threads(4)
    torch.manual_seed(0)
    energy = get_model('ebm')
    weights = [p.detach().clone() for p in energy.parameters()]
    samples = generate_samples(energy, torch.rand(3, 3, 32, 32) * 2 - 1, 3, 10.0, 0.005)
    assert samples.shape == (3, 3, 32, 32) and not samples.requires_grad
    assert all(torch.equal(w, p) for w, p in zip(weights, energy.parameters()))
    assert all(p.grad is None for p in energy.parameters())
    diffusion = get_model('diffusion')
    x = torch.randn(2, 3, 32, 32)
    noise, signal = offset_cosine_diffusion_schedule(torch.tensor([0., 1.]).view(2, 1, 1, 1))
    assert torch.allclose(noise**2 + signal**2, torch.ones_like(noise))
    assert diffusion.network(x, noise**2).shape == x.shape
    optimizer = torch.optim.Adam(diffusion.network.parameters(), lr=1e-4)
    assert torch.isfinite(torch.tensor(diffusion.train_step(x, optimizer, torch.nn.MSELoss())))
    assert all(p.grad is None for p in diffusion.ema_network.parameters())
    from app.main import app
    client = TestClient(app)
    checks = []
    for endpoint in ['/', '/docs', '/embedding?word=apple']:
        response = client.get(endpoint)
        assert response.status_code == 200
        checks.append({'endpoint': endpoint, 'status': response.status_code})
    response = client.post('/generate', json={'start_word': 'the', 'length': 5})
    assert response.status_code == 200
    for endpoint in ['/gan/generate?num_samples=2', '/ebm/generate?num_samples=2&steps=5',
                     '/diffusion/generate?num_samples=2&steps=5']:
        response = client.get(endpoint)
        assert response.status_code == 200, response.text
        assert response.headers['content-type'] == 'image/png'
        image = Image.open(BytesIO(response.content));image.verify()
        checks.append({'endpoint': endpoint, 'status': 200, 'content_type': 'image/png'})
    buffer = BytesIO();Image.new('RGB', (32, 32)).save(buffer, format='PNG')
    response = client.post('/classify-image', files={'file': ('test.png', buffer.getvalue(), 'image/png')})
    assert response.status_code == 200
    checks.append({'endpoint': '/classify-image', 'status': 200})
    for endpoint in ['/ebm/generate?num_samples=0', '/diffusion/generate?steps=0']:
        assert client.get(endpoint).status_code == 422
    from app import main as api
    from unittest.mock import patch
    api.image_models.clear()
    with patch('app.main.load_image_model', side_effect=FileNotFoundError('missing checkpoint')):
        assert client.get('/ebm/generate').status_code == 503
        assert client.get('/diffusion/generate').status_code == 503
    result = {'model_checks': 'passed', 'api_checks': checks,
              'invalid_parameters': 422, 'missing_checkpoint': 503,
              'docker': 'not tested; Docker is unavailable in this environment'}
    Path('results/verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
