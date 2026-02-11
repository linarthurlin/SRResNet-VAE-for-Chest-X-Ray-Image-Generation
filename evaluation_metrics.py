import sys
import os
import torch
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader
from ignite.engine import Engine
from ignite.metrics import FID, InceptionScore
from models.vae import VAE

def evaluation_step(model, device):
    def step(engine, batch):
        with torch.no_grad():
            real_images, _ = batch
            real_images = real_images.to(device)
            batch_size = real_images.size(0)
            
            fake_images = model.generate(batch_size, device)
            
            if real_images.shape[1] == 1:
                real_images = real_images.repeat(1, 3, 1, 1)
            if fake_images.shape[1] == 1:
                fake_images = fake_images.repeat(1, 3, 1, 1)
            
            return fake_images, real_images
    
    return step

if __name__ == "__main__":
    latent_dim = 128
    input_dim = 128
    batch_size = 64
    num_samples = 1000
    checkpoint_path = 'models/checkpoints/vae_final.pth'
    data_path = 'chest_xray/test'
    save_path = 'evaluation_results.txt'
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Evaluating model: {checkpoint_path}")
    
    model = VAE(latent_dim=latent_dim, input_dim=input_dim).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    
    transform = transforms.Compose([
        transforms.Resize((input_dim, input_dim)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
    ])
    
    test_dataset = torchvision.datasets.ImageFolder(root=data_path, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    
    eval_step = evaluation_step(model, device)
    evaluator = Engine(eval_step)
    
    fid_metric = FID(device=device)
    is_metric = InceptionScore(device=device, output_transform=lambda x: x[0])
    
    fid_metric.attach(evaluator, "fid")
    is_metric.attach(evaluator, "inception_score")
    
    print(f"\nRunning evaluation on {num_samples} samples...")
    
    max_batches = min(len(test_loader), (num_samples + batch_size - 1) // batch_size)
    state = evaluator.run(test_loader, max_epochs=1, epoch_length=max_batches)
    
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(f"FID Score: {state.metrics['fid']:.4f}")
    print(f"\nInception Score: {state.metrics['inception_score']:.4f}")
    print("="*50)

    with open(save_path, 'w') as f:
        f.write(f"Evaluation Results\n")
        f.write(f"==================\n")
        f.write(f"Checkpoint: {checkpoint_path}\n")
        f.write(f"Latent Dim: {latent_dim}\n")
        f.write(f"Input Dim: {input_dim}\n")
        f.write(f"\nMetrics:\n")
        f.write(f"FID Score: {state.metrics['fid']:.4f}\n")
        f.write(f"Inception Score: {state.metrics['inception_score']:.4f}\n")
    
    print(f"\nResults saved to: {save_path}")

