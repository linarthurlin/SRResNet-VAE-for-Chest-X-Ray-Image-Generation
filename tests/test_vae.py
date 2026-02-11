import sys
import os
import torch
import torchvision
from torchvision import transforms
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.vae import VAE

BATCH_SIZE = 64
INPUT_DIM = 128
LATENT_DIM = 128
BASE_CHANNELS = 32

# CHECKPOINT_PATH = "models/checkpoints/vae_final.pth"
CHECKPOINT_PATH = "models/checkpoints/vae_epoch_300.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    test_model = VAE(latent_dim=LATENT_DIM, input_dim=INPUT_DIM, base_channels=BASE_CHANNELS).to(device)

    if os.path.exists(CHECKPOINT_PATH):
        print(f"Loading checkpoint: {CHECKPOINT_PATH}")
        test_model.load_state_dict(torch.load(CHECKPOINT_PATH), strict=False)
    else:
        print(f"Error: Checkpoint not found at {CHECKPOINT_PATH}")
        return

    test_model.eval()

    transform = transforms.Compose([
        transforms.Resize((INPUT_DIM, INPUT_DIM)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
    ])

    test_dataset = torchvision.datasets.ImageFolder(root='chest_xray/test', transform=transform)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=True)
    os.makedirs("tests", exist_ok=True)

    print(f"Testing VAE model (Latent: {test_model.latent_dim}, Input: {test_model.input_dim})...")
    
    with torch.no_grad():
        real_images, _ = next(iter(test_loader))
        real_images = real_images.to(device)
        recon_images, _, _ = test_model(real_images)
        
        n_show = min(8, real_images.size(0))
        comparison = torch.cat([real_images[:n_show], recon_images[:n_show]])
        
        torchvision.utils.save_image(comparison, "tests/test_reconstruction.png", nrow=n_show, normalize=True)
        print("Saved 'tests/test_reconstruction.png'")
        
        samples = test_model.generate(num_samples=8, device=device)
        
        torchvision.utils.save_image(samples, "tests/test_generation.png", nrow=4, normalize=True)
        print("Saved 'tests/test_generation.png'")

if __name__ == "__main__":
    main()