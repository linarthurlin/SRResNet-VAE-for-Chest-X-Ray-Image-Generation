import torch
from torch.autograd import Variable
import numpy as np
import torch.nn.functional as F
from torch import nn
from torch import distributions
import torchvision.models as models

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = self.act(out)
        return out

class PixelShuffleUpsample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(PixelShuffleUpsample, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels * 4, kernel_size=3, stride=1, padding=1)
        self.bn = nn.BatchNorm2d(out_channels * 4)
        self.pixel_shuffle = nn.PixelShuffle(upscale_factor=2)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.pixel_shuffle(self.bn(self.conv(x))))
    
# SRResNet VAE
class VAE(nn.Module):
    def __init__(self, latent_dim=128, input_dim=128, base_channels=32):
        super(VAE, self).__init__()
        self.latent_dim = latent_dim
        self.input_dim = input_dim
        self.feature_size = input_dim // 16
        self.base_channels = base_channels

        c1 = self.base_channels
        c2 = self.base_channels * 2
        c3 = self.base_channels * 4
        c4 = self.base_channels * 8
        c5 = self.base_channels * 16

        self.deepest_channel = c5

        self.enc_stem = nn.Sequential(
            nn.Conv2d(1, c1, 3, 1, 1),
            nn.SiLU()
        )

        self.enc1 = ResidualBlock(c1, c2, stride=2)
        self.enc2 = ResidualBlock(c2, c3, stride=2)
        self.enc3 = ResidualBlock(c3, c4, stride=2)
        self.enc4 = ResidualBlock(c4, c5, stride=2)

        self.flatten_dim = c5 * self.feature_size * self.feature_size
        self.fc_mu = nn.Linear(self.flatten_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_dim, latent_dim)

        # Decoder
        self.decoder_input = nn.Linear(latent_dim, self.flatten_dim)

        self.up4 = PixelShuffleUpsample(c5, c4)
        self.res4 = ResidualBlock(c4, c4) 
        
        # 16 -> 32
        self.up3 = PixelShuffleUpsample(c4, c3)
        self.res3 = ResidualBlock(c3, c3)
        
        # 32 -> 64
        self.up2 = PixelShuffleUpsample(c3, c2)
        self.res2 = ResidualBlock(c2, c2)
        
        # 64 -> 128
        self.up1 = PixelShuffleUpsample(c2, c1)
        self.res1 = ResidualBlock(c1, c1)
        
        self.final_layer = nn.Sequential(
            nn.Conv2d(c1, c1, 3, 1, 1),
            nn.SiLU(),
            nn.Conv2d(c1, 1, 3, 1, 1),
            nn.Sigmoid()
        )

        # Buffer
        self.register_buffer('prior_mean', torch.zeros(1, latent_dim))
        self.register_buffer('prior_std', torch.ones(1, latent_dim))

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x):
        # Encoder
        x = self.enc_stem(x)
        x = self.enc1(x)
        x = self.enc2(x)
        x = self.enc3(x)
        x = self.enc4(x)
        
        x_flat = torch.flatten(x, start_dim=1)
        mu = self.fc_mu(x_flat)
        logvar = self.fc_logvar(x_flat)
        z = self.reparameterize(mu, logvar)

        # Decoder
        z_projected = self.decoder_input(z)
        z_input = z_projected.view(-1, self.deepest_channel, self.feature_size, self.feature_size)
        
        x = self.res4(self.up4(z_input))
        x = self.res3(self.up3(x))
        x = self.res2(self.up2(x))
        x = self.res1(self.up1(x))

        recon_x = self.final_layer(x)
        
        return recon_x, mu, logvar
    
    @torch.no_grad()
    def update_priors(self, dataloader, device):
        self.eval()
        all_mus = []
        for images, _ in dataloader:
            images = images.to(device)
            # Encoder
            x = self.enc_stem(images)
            x = self.enc1(x)
            x = self.enc2(x)
            x = self.enc3(x)
            x = self.enc4(x)
            x_flat = torch.flatten(x, start_dim=1)
            mu = self.fc_mu(x_flat)
            all_mus.append(mu)
        all_mus = torch.cat(all_mus, dim=0)
        self.prior_mean.copy_(torch.mean(all_mus, dim=0, keepdim=True))
        self.prior_std.copy_(torch.std(all_mus, dim=0, keepdim=True))
    
    @torch.no_grad()
    def generate(self, num_samples, device):
        z = torch.randn(num_samples, self.latent_dim).to(device)
        z = z * self.prior_std + self.prior_mean
        z_projected = self.decoder_input(z)
        z_input = z_projected.view(-1, self.deepest_channel, self.feature_size, self.feature_size)
        
        x = self.res4(self.up4(z_input))
        x = self.res3(self.up3(x))
        x = self.res2(self.up2(x))
        x = self.res1(self.up1(x))
        return self.final_layer(x)
    
def vae_loss_function(recon_x, x, mu, logvar, beta=1.0):
    x = torch.clamp(x, min=0.0, max=1.0)
    recon_x = torch.clamp(recon_x, min=1e-6, max=1-1e-6)

    # recon_loss = F.mse_loss(recon_x, x, reduction='sum')
    recon_loss = F.l1_loss(recon_x, x, reduction='sum')
    
    # KL Divergence
    logvar = torch.clamp(logvar, max=10.0)
    KL_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

    return recon_loss + beta * KL_loss