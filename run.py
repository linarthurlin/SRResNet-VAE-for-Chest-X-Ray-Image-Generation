import os
import torch
import torchvision
import torch.optim as optim
from torchvision import transforms
import matplotlib.pyplot as plt
from models.vae import VAE, vae_loss_function

if __name__ == "__main__":
    num_epochs = 300
    learning_rate = 2e-4
    weight_decay = 1e-5
    batch_size = 64
    latent_dim = 128
    input_dim = 128
    base_channels = 32
    beta_min = 0.0
    beta_max = 0.001
    annealing_epochs = 50

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    
    transform = transforms.Compose([
        transforms.Resize((input_dim, input_dim)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
    ])

    train_dataset = torchvision.datasets.ImageFolder(root='chest_xray/train', transform=transform)
    # test_dataset = torchvision.datasets.ImageFolder(root='chest_xray/test', transform=transform)
    train_loader = torch.utils.data.DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=8, 
        pin_memory=True,
        persistent_workers=True, 
        prefetch_factor=4
    )

    model = VAE(latent_dim, input_dim, base_channels).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)
    # scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-6)

    save_dir = "models/checkpoints"
    os.makedirs(save_dir, exist_ok=True)
    
    loss_history = []
    lr_history = []

    print(f"Using device: {device}")

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        
        if epoch < annealing_epochs:
            beta = beta_min + (beta_max - beta_min) * (epoch / annealing_epochs)
        else:
            beta = beta_max

        for i, (images, _) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)

            recon_batch, mu, logvar = model(images)
            # loss = vae_loss_function(recon_batch, images, mu, logvar, beta)
            loss = vae_loss_function(recon_batch, images, mu, logvar, beta)
            loss = loss / images.size(0)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

            optimizer.step()

            train_loss += loss.item()
        
        avg_loss = train_loss / len(train_loader)
        loss_history.append(avg_loss)

        scheduler.step()
        # scheduler.step(avg_loss)
        current_lr = optimizer.param_groups[0]['lr']
        lr_history.append(current_lr)

        if (epoch + 1) % 10 == 0:
            model.update_priors(train_loader, device)
            checkpoint_path = os.path.join(save_dir, f"vae_epoch_{epoch+1}.pth")
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}, Beta: {beta:.4f}, LR: {current_lr:.8f}")

    torch.save(model.state_dict(), os.path.join(save_dir, "vae_final.pth"))

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss', color='tab:red')
    ax1.plot(range(1, num_epochs + 1), loss_history, color='tab:red', label='Training Loss')
    ax1.tick_params(axis='y', labelcolor='tab:red')
    ax1.grid(True, linestyle='--', alpha=0.6)

    ax2 = ax1.twinx()  
    ax2.set_ylabel('Learning Rate', color='tab:blue')
    ax2.plot(range(1, num_epochs + 1), lr_history, color='tab:blue', linestyle='--', label='Learning Rate')
    ax2.tick_params(axis='y', labelcolor='tab:blue')

    plt.title('VAE Training Loss & Learning Rate Decay')
    fig.tight_layout()  
    plt.savefig('training_curves.png')
    print("Training curves saved to training_curves.png")
    plt.show()