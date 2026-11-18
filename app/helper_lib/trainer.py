import torch
from tqdm import tqdm


def train_gan(model, data_loader, criterion, optimizer, device="cpu", epochs=10):
    model.to(device)
    gen = model.generator
    discriminator = model.discriminator
    for epoch in range(epochs):
        model.train()
        progress = tqdm(data_loader, ncols=120, desc=f"Epoch {epoch + 1}/{epochs}")
        for batch_number, (real, _) in enumerate(progress):
            real = real.to(device)
            batch_size = real.size(0)
            real_labels = torch.ones(batch_size, 1, device=device)
            fake_labels = torch.zeros(batch_size, 1, device=device)

            # Standard GAN discriminator loss, as introduced in the class notebook.
            noise = torch.randn(batch_size, gen.z_dim, device=device)
            fake = gen(noise).detach()
            loss_discriminator = (
                criterion(discriminator(real), real_labels)
                + criterion(discriminator(fake), fake_labels)
            )
            discriminator.zero_grad()
            loss_discriminator.backward()
            optimizer["discriminator"].step()

            # Generator tries to have its images classified as real.
            noise = torch.randn(batch_size, gen.z_dim, device=device)
            fake = gen(noise)
            loss_gen = criterion(discriminator(fake), real_labels)
            gen.zero_grad()
            loss_gen.backward()
            optimizer["generator"].step()

            if batch_number % 100 == 0:
                progress.set_postfix({"D loss": f"{loss_discriminator.item():.4f}",
                                      "G loss": f"{loss_gen.item():.4f}"})
    return model



def train_energy(model, train_loader, val_loader, optimizer, device, epochs, checkpoint_path):
    history = []
    for epoch in range(epochs):
        model.reset_metrics()
        for batch, (images, _) in enumerate(train_loader):
            model.train_step(images.to(device), optimizer)
            if (batch + 1) % 100 == 0:
                print(f"EBM epoch {epoch+1}: batch {batch+1}/{len(train_loader)}", flush=True)
        train_metrics = model.metrics()
        model.reset_metrics()
        for images, _ in val_loader:
            val_metrics = model.test_step(images.to(device))
        row = {'epoch': epoch + 1, **{'train_' + k: v for k, v in train_metrics.items()},
               **{'val_' + k: v for k, v in val_metrics.items()}}
        history.append(row)
        torch.save({'model_state_dict': model.model.state_dict(), 'epoch': epoch + 1,
                    'optimizer_state_dict': optimizer.state_dict(), 'metrics': row,
                    'step_size': model.step_size, 'noise': model.noise}, checkpoint_path)
        print(row, flush=True)
    return history


def train_diffusion(model, train_loader, val_loader, optimizer, loss_fn,
                    device, epochs, checkpoint_path):
    history = []
    best_val_loss = float('inf')
    for epoch in range(epochs):
        total, count = 0.0, 0
        model.train()
        for batch, (images, _) in enumerate(train_loader):
            loss = model.train_step(images.to(device), optimizer, loss_fn)
            if (batch + 1) % 100 == 0:
                print(f"Diffusion epoch {epoch+1}: batch {batch+1}/{len(train_loader)}", flush=True)
            total += loss * images.size(0)
            count += images.size(0)
        train_loss = total / count
        total, count = 0.0, 0
        model.eval()
        for images, _ in val_loader:
            total += model.test_step(images.to(device), loss_fn) * images.size(0)
            count += images.size(0)
        row = {'epoch': epoch + 1, 'train_loss': train_loss, 'val_loss': total / count}
        history.append(row)
        checkpoint = {'epoch': epoch + 1, 'model_state_dict': model.network.state_dict(),
                      'ema_model_state_dict': model.ema_network.state_dict(),
                      'optimizer_state_dict': optimizer.state_dict(), **row,
                      'normalizer_mean': model.normalizer_mean,
                      'normalizer_std': model.normalizer_std}
        torch.save(checkpoint, checkpoint_path)
        if row['val_loss'] < best_val_loss:
            best_val_loss = row['val_loss']
            torch.save(checkpoint, checkpoint_path.with_name('cifar10_diffusion_best.pth'))
        print(row, flush=True)
    return history
