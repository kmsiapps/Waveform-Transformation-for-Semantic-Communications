"""Image codec for the three small CNN checkpoints."""
import torch
import torch.nn as nn

from models.SemELIC.block import ResidualBlock
from models.SemELIC.channel import AWGN


def conv(ch_in, ch_out):
    return nn.Conv2d(ch_in, ch_out, 5, stride=2, padding=2)


def deconv(ch_in, ch_out):
    return nn.ConvTranspose2d(ch_in, ch_out, 5, stride=2, padding=2, output_padding=1)


class SemELIC(nn.Module):
    def __init__(self, N=192, M=320, small=True, snrdB=10, num_symbols=16384, **kwargs):
        super().__init__()
        self.N = int(N)
        self.M = int(M)

        if not small:
            raise ValueError("The paper checkpoints use the small CNN (small=True).")
        self.g_a = nn.Sequential(
            conv(3, N),
            ResidualBlock(N),
            conv(N, N),
            ResidualBlock(N),
            conv(N, N),
            ResidualBlock(N),
            conv(N, M),
        )

        self.g_s = nn.Sequential(
            deconv(M, N),
            ResidualBlock(N),
            deconv(N, N),
            ResidualBlock(N),
            deconv(N, N),
            ResidualBlock(N),
            deconv(N, 3),
        )
        # Assume H, W = 256, 256
        if 'CIFAR' in kwargs and kwargs['CIFAR'] == True:
            HW = 32
        else:
            HW = 256
        H_s, H_w = HW//self.downsampling_factor, HW//self.downsampling_factor
        proj_dim = num_symbols // (H_s * H_w) * 2
        self.enc_proj = nn.Conv2d(M, proj_dim, 1) 
        self.dec_proj = nn.Conv2d(proj_dim, M, 1)
        self.channel = AWGN(snrdB=snrdB)


    @property
    def downsampling_factor(self) -> int:
        return 2 ** 4

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=.02)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)


    def forward(self, x):
        x = x.permute(0, 3, 1, 2).contiguous() # BHWC to BCHW
        y = self.g_a(x)
        y = self.enc_proj(y)
        y = y.permute(0, 2, 3, 1).contiguous() # BCHW to BHWC
        B, H, W, C = y.shape
        y = y.reshape(B, -1, 2)
        
        y = torch.complex(y[..., 0], y[..., 1])
        
        y_hat = self.channel(y)
        
        y_hat = torch.stack((y_hat.real, y_hat.imag), dim=-1)
        y_hat = y_hat.reshape(B, H, W, C)
        y_hat = y_hat.permute(0, 3, 1, 2).contiguous() # BHWC to BCHW
        y_hat = self.dec_proj(y_hat)
        x_hat = self.g_s(y_hat)

        # return x_hat
        return {
            "x_hat": x_hat, "y":y
        }



class SemELIC_enc(SemELIC):
    def forward(self, x):
        x = x.permute(0, 3, 1, 2).contiguous() # BHWC to BCHW
        y = self.g_a(x)
        y = self.enc_proj(y)
        y = y.permute(0, 2, 3, 1).contiguous() # BCHW to BHWC
        B, H, W, C = y.shape
        y = y.reshape(B, H, W, C//2, 2)
        y = torch.complex(y[..., 0], y[..., 1])
        return y




class SemELIC_dec(SemELIC):
    def forward(self, y_hat):
        # reviseted by CDH, @250825/ 19:53
        y_hat = torch.stack((y_hat.real, y_hat.imag), dim=-1)
        b, h, w, c, iq = y_hat.shape
        y_hat = y_hat.reshape(b, h, w, c*iq)

        y_hat = y_hat.permute(0, 3, 1, 2).contiguous() # BHWC to BCHW
        y_hat = self.dec_proj(y_hat)
        x_hat = self.g_s(y_hat)
        x_hat = x_hat.permute(0, 2, 3, 1).contiguous() # BCHW to BHWC
        
        return x_hat

        
