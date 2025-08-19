import os
import torch
from torch.utils.data import DataLoader
from model import SimpleUNet, PatchDiscriminator
from utils.dataset import DerainDataset
from utils.losses import mse, PerceptualLoss, gan_discriminator_loss, gan_generator_loss
import torch.optim as optim
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim

def main():
    # --- Configuration ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    epochs = 5
    batch_size = 4
    lr = 2e-4
    lambda_perc = 0.01
    lambda_gan = 0.001

    # Ensure checkpoints directory exists
    os.makedirs("checkpoints", exist_ok=True)

    # --- Datasets ---
    train_ds = DerainDataset(
        rainy_dir="rainy_image_dataset/training/rainy_image",
        clear_dir="rainy_image_dataset/training/ground_truth"
    )
    test_ds = DerainDataset(
        rainy_dir="rainy_image_dataset/testing/rainy_image",
        clear_dir="rainy_image_dataset/testing/ground_truth"
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=2)

    # --- Models ---
    G = SimpleUNet().to(device)
    D = PatchDiscriminator().to(device)

    # --- Losses & Optimizers ---
    perc_loss = PerceptualLoss().to(device)
    optG = optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    optD = optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))

    # --- Training Loop ---
    for ep in range(1, epochs + 1):
        G.train(); D.train()
        running = { 'rec': 0.0, 'perc': 0.0, 'gan': 0.0, 'd': 0.0 }
        pbar = tqdm(train_loader, desc=f"Epoch {ep}/{epochs}")

        for rain, clear in pbar:
            rain, clear = rain.to(device), clear.to(device)

            # -- Discriminator Update --
            fake = G(rain).detach()
            real_pred = D(clear)
            fake_pred = D(fake)
            lossD = gan_discriminator_loss(real_pred, fake_pred)
            optD.zero_grad(); lossD.backward(); optD.step()

            # -- Generator Update --
            fake = G(rain)
            loss_rec = mse(fake, clear)
            loss_perc = perc_loss(fake, clear)
            loss_gan = gan_generator_loss(D(fake))
            lossG = loss_rec + lambda_perc * loss_perc + lambda_gan * loss_gan
            optG.zero_grad(); lossG.backward(); optG.step()

            # Accumulate
            running['d'] += lossD.item()
            running['rec'] += loss_rec.item()
            running['perc'] += loss_perc.item()
            running['gan'] += loss_gan.item()

            pbar.set_postfix({
                'D': f"{running['d']/(pbar.n+1):.4f}",
                'Rec': f"{running['rec']/(pbar.n+1):.4f}",
                'Perc': f"{running['perc']/(pbar.n+1):.4f}",
                'GAN': f"{running['gan']/(pbar.n+1):.4f}" 
            })

        # --- Validation ---
        G.eval()
        total_mse = 0.0
        total_ssim = 0.0
        with torch.no_grad():
            for rain, clear in test_loader:
                rain, clear = rain.to(device), clear.to(device)
                pred = G(rain)
                total_mse += mse(pred, clear).item()
                p_np = pred.squeeze().permute(1,2,0).cpu().numpy()
                c_np = clear.squeeze().permute(1,2,0).cpu().numpy()
                total_ssim += ssim(c_np, p_np, channel_axis=2, data_range=1.0)
        avg_mse = total_mse / len(test_loader)
        avg_ssim = total_ssim / len(test_loader)
        print(f"Epoch {ep} Validation -> MSE: {avg_mse:.4f}, SSIM: {avg_ssim:.4f}")

        # --- Save checkpoints ---
        torch.save(G.state_dict(), f"checkpoints/G_ep{ep}.pth")
        torch.save(D.state_dict(), f"checkpoints/D_ep{ep}.pth")
        # Overwrite default weights for inference
        torch.save(G.state_dict(), "derain_model.pth")
    print("Training complete.")

if __name__ == '__main__':
    main()
