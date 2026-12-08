# Assignment 5 — Reinforcement learning for GPT-2

I followed the Module 9 Class Activity by fine-tuning `openai-community/gpt2` for question answering on a small subset of `berkeley-nest/Nectar`. For each prompt, I took the highest-ranked answer and used next-token cross-entropy on the answer tokens. I used the first 86 records for training and the next 10 for held-out loss.

Starting from those weights, I adapted the language RL practical's policy-gradient update. I used yes/no questions and chose a format where the response begins with the word Yes or No. Each RL episode samples the first token and returns 1 for the expected Yes or No and 0 otherwise. I weight the sampled action's log probability by that return. The API defaults to one generated token for a concise Yes or No answer and returns the decoded model output directly.

## Run inference with Docker

From the extracted submission folder, where `data/assignment5/rl` contains the model and tokenizer:

```bash
docker build -t sps-genai-a5 .
docker run --rm -p 8000:80 --mount "type=bind,source=${PWD}/data/assignment5/rl,target=/code/data/assignment5/rl,readonly" sps-genai-a5
```

Query the new endpoint, or try it at `http://localhost:8000/docs`. The `start_word` field carries the full question and `length` is the maximum number of new tokens.

```bash
curl --fail-with-body -X POST http://localhost:8000/generate_with_llm \
  -H 'Content-Type: application/json' \
  -d '{"start_word":"Is Rome the capital of Italy?","length":1}'
```

## Reproduce training

```bash
uv run --frozen --with datasets==3.6.0 python train_assignment5.py
```

The command performs both Module 9 fine-tuning and RL post-training, then saves the checkpoint under `data/assignment5/rl`. It downloads GPT-2 and streams the Nectar training split. If streaming is unavailable, download the [Nectar training parquet](https://huggingface.co/api/datasets/berkeley-nest/Nectar/parquet/default/train/0.parquet) and pass `--nectar-parquet /path/to/nectar.parquet` to the same command. The script selects CUDA when available, and otherwise uses CPU.

The submitted evaluation JSON records held-out cross-entropy, RL batch rewards and six evaluation prompts with the same generation settings before and after RL. The report gives separate totals for format and answer correctness on these six examples. The theory PDF shows the derivations for both questions.

# Assignment 4: CIFAR-10 Energy and Diffusion Models

I extended my existing FastAPI application with energy-based and diffusion
image generators using CIFAR-10. I follow the supplied Module 8 practicals
and keep the existing text, embedding, classification, and GAN endpoints.

## Implementation

| File | Purpose |
| --- | --- |
| `app/helper_lib/energy.py` | Energy network, Langevin sampler, replay buffer, and EBM training step |
| `app/helper_lib/diffusion.py` | Sinusoidal embedding, noise schedules, residual UNet, and diffusion model |
| `app/helper_lib/model.py` | Model factory and existing GAN |
| `app/helper_lib/trainer.py` | Training loops |
| `app/image_models.py` | Loading the new checkpoints and EBM generation |
| `app/main.py` | FastAPI endpoints |
| `train_assignment4.py` | CIFAR-10 preprocessing, training, and checkpoint saving |
| `Assignment4_Models.ipynb` | Executed model walkthrough and sample generation |
| `verify_assignment4.py` | Gradient, model-loading, and API checks |
| `results/` | Actual training configurations, losses, and generated samples |

Both models use native 32 x 32 RGB images. I reserve 5,000 of the 50,000
CIFAR-10 training images for validation and train on the remaining 45,000,
using seed 0. Labels are not used for generation.

For the EBM, I change the class example's input and sampled images from
one channel to three. Images are scaled to [-1, 1]. Langevin sampling
updates image pixels using `torch.autograd.grad`, Gaussian noise, and
clipped input gradients. The buffer retains up to 8,192 samples and
refreshes approximately 5% with random images. For weight updates, I
detach sampled images and minimize:

`mean(E(real)) - mean(E(fake)) + 0.1 * (mean(E(real)^2) + mean(E(fake)^2))`.

I keep the class parameter-gradient clipping threshold of 0.1, use 60
sampling steps during training, step size 10, and noise standard deviation
0.005. I fix the practical's undefined `device` reference and match the
buffer sample count to the current batch size.

For diffusion, I standardize RGB channels using training-set statistics.
I keep the class residual UNet, sinusoidal noise-variance embedding,
offset cosine schedule, iterative reverse process, and EMA decay of 0.8.
The UNet predicts the sampled Gaussian noise, with mean squared error as
the training loss. Generation uses the EMA network. The image-size argument
is 32 for CIFAR-10; the UNet blocks and widths follow the practical.

I supply the dataset and optimizer initialization omitted from the
practicals. Both models use Adam with learning rate 0.0001 and batch size 64.

## Completed training

Each model was trained for two epochs on all 45,000 training images.

| Model | Final training metric | Final validation metric |
| --- | --- | --- |
| EBM | Total loss 0.000535 | Real-minus-random energy gap -0.401817 |
| Diffusion | Noise MSE 0.104713 | Noise MSE 0.094653 |

The generated samples remain noisy and mainly show colors and textures.
These early runs do not demonstrate convergence or consistently recognizable
objects. The EBM validation energy gap is not an image-quality metric.

![EBM samples](results/ebm_samples.png)

![Diffusion samples](results/diffusion_samples.png)

## Run the API

Use Python 3.12 and uv, from the project root:

```bash
uv sync --frozen
uv run --frozen fastapi dev app/main.py
```

Open http://127.0.0.1:8000/docs. Trained checkpoints are included in `app/`.

| Method | Endpoint | Response |
| --- | --- | --- |
| GET | `/ebm/generate?num_samples=10&steps=256` | EBM PNG grid |
| GET | `/diffusion/generate?num_samples=10&steps=100` | Diffusion PNG grid |
| GET | `/gan/generate?num_samples=10` | Existing MNIST GAN PNG grid |
| POST | `/classify-image` | Existing CIFAR-10 classification |
| POST | `/generate` | Existing bigram text generation |
| GET | `/embedding?word=apple` | Existing word embedding |

For the two new endpoints, `num_samples` is 1-25 and `steps` is 1-1000.
Missing checkpoints return HTTP 503 with instructions to train the model.

## Reproduce training

```bash
uv sync --frozen
uv pip install -r requirements-training.txt
uv run --no-sync python train_assignment4.py --model both --epochs 2 --sampling-steps 60
```

Use `--model ebm` or `--model diffusion` to train one model, and increase
`--epochs` for longer training. Training selects CUDA, MPS, or CPU, in that
order. It downloads CIFAR-10 to `data/` and replaces checkpoints and results.
The diffusion checkpoint includes EMA weights and normalization statistics.
The API loads the latest checkpoint; training also writes a separate best
checkpoint, which is omitted here to avoid duplicating model weights.

## Verification and Docker

```bash
uv run --no-sync python verify_assignment4.py
```

The checks passed for tensor shapes, finite diffusion loss, the schedule
identity, sampling without weight updates, EMA gradients, checkpoint loading,
PNG responses, invalid parameters, missing checkpoints, and existing API
routes. The script writes `results/verification.json` locally.

The existing Docker configuration is retained.

```bash
docker build -t assignment4-generators .
docker run --rm -p 8001:80 assignment4-generators
```

Then open http://127.0.0.1:8001/docs.

## References

- Assignment4.pdf.
- Module 8 Energy Based and Diffusion Models slides.
- Module_8_Practical_1_EnergyBasedMethods.ipynb.
- Module_8_Practical_2_DiffusionMethods.ipynb.
