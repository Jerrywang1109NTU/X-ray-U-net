"""
Advanced UNet Models for Thin Wire Segmentation
Based on latest research: UNet++, Attention UNet, and boundary detection
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============= UNet++ Implementation =============
# Paper: UNet++: A Nested U-Net Architecture (https://arxiv.org/abs/1807.10165)

class ConvBlock(nn.Module):
    """Standard convolution block"""
    def __init__(self, in_ch, out_ch):
        super(ConvBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.conv(x)


class UNetPlusPlus(nn.Module):
    """
    UNet++ with nested and dense skip connections
    Better for small object segmentation like thin wires
    """
    def __init__(self, in_channels=3, n_classes=1, deep_supervision=False):
        super(UNetPlusPlus, self).__init__()
        
        self.deep_supervision = deep_supervision
        nb_filter = [32, 64, 128, 256, 512]
        
        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        
        # Column 0
        self.conv0_0 = ConvBlock(in_channels, nb_filter[0])
        self.conv1_0 = ConvBlock(nb_filter[0], nb_filter[1])
        self.conv2_0 = ConvBlock(nb_filter[1], nb_filter[2])
        self.conv3_0 = ConvBlock(nb_filter[2], nb_filter[3])
        self.conv4_0 = ConvBlock(nb_filter[3], nb_filter[4])
        
        # Column 1
        self.conv0_1 = ConvBlock(nb_filter[0]+nb_filter[1], nb_filter[0])
        self.conv1_1 = ConvBlock(nb_filter[1]+nb_filter[2], nb_filter[1])
        self.conv2_1 = ConvBlock(nb_filter[2]+nb_filter[3], nb_filter[2])
        self.conv3_1 = ConvBlock(nb_filter[3]+nb_filter[4], nb_filter[3])
        
        # Column 2
        self.conv0_2 = ConvBlock(nb_filter[0]*2+nb_filter[1], nb_filter[0])
        self.conv1_2 = ConvBlock(nb_filter[1]*2+nb_filter[2], nb_filter[1])
        self.conv2_2 = ConvBlock(nb_filter[2]*2+nb_filter[3], nb_filter[2])
        
        # Column 3
        self.conv0_3 = ConvBlock(nb_filter[0]*3+nb_filter[1], nb_filter[0])
        self.conv1_3 = ConvBlock(nb_filter[1]*3+nb_filter[2], nb_filter[1])
        
        # Column 4
        self.conv0_4 = ConvBlock(nb_filter[0]*4+nb_filter[1], nb_filter[0])
        
        if self.deep_supervision:
            self.final1 = nn.Conv2d(nb_filter[0], n_classes, kernel_size=1)
            self.final2 = nn.Conv2d(nb_filter[0], n_classes, kernel_size=1)
            self.final3 = nn.Conv2d(nb_filter[0], n_classes, kernel_size=1)
            self.final4 = nn.Conv2d(nb_filter[0], n_classes, kernel_size=1)
        else:
            self.final = nn.Conv2d(nb_filter[0], n_classes, kernel_size=1)
    
    def forward(self, x):
        # Column 0
        x0_0 = self.conv0_0(x)
        x1_0 = self.conv1_0(self.pool(x0_0))
        x2_0 = self.conv2_0(self.pool(x1_0))
        x3_0 = self.conv3_0(self.pool(x2_0))
        x4_0 = self.conv4_0(self.pool(x3_0))
        
        # Column 1
        x0_1 = self.conv0_1(torch.cat([x0_0, self.up(x1_0)], 1))
        x1_1 = self.conv1_1(torch.cat([x1_0, self.up(x2_0)], 1))
        x2_1 = self.conv2_1(torch.cat([x2_0, self.up(x3_0)], 1))
        x3_1 = self.conv3_1(torch.cat([x3_0, self.up(x4_0)], 1))
        
        # Column 2
        x0_2 = self.conv0_2(torch.cat([x0_0, x0_1, self.up(x1_1)], 1))
        x1_2 = self.conv1_2(torch.cat([x1_0, x1_1, self.up(x2_1)], 1))
        x2_2 = self.conv2_2(torch.cat([x2_0, x2_1, self.up(x3_1)], 1))
        
        # Column 3
        x0_3 = self.conv0_3(torch.cat([x0_0, x0_1, x0_2, self.up(x1_2)], 1))
        x1_3 = self.conv1_3(torch.cat([x1_0, x1_1, x1_2, self.up(x2_2)], 1))
        
        # Column 4
        x0_4 = self.conv0_4(torch.cat([x0_0, x0_1, x0_2, x0_3, self.up(x1_3)], 1))
        
        if self.deep_supervision:
            output1 = self.final1(x0_1)
            output2 = self.final2(x0_2)
            output3 = self.final3(x0_3)
            output4 = self.final4(x0_4)
            return [output1, output2, output3, output4]
        else:
            return self.final(x0_4)


# ============= Attention UNet =============
# Attention gates help focus on thin structures

class AttentionBlock(nn.Module):
    """Attention gate for focusing on relevant features"""
    def __init__(self, F_g, F_l, F_int):
        super(AttentionBlock, self).__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class AttentionUNet(nn.Module):
    """
    UNet with Attention Gates
    Better for focusing on thin wire structures
    """
    def __init__(self, in_channels=3, n_classes=1):
        super(AttentionUNet, self).__init__()
        
        filters = [64, 128, 256, 512, 1024]
        
        # Encoder
        self.conv1 = ConvBlock(in_channels, filters[0])
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.conv2 = ConvBlock(filters[0], filters[1])
        self.pool2 = nn.MaxPool2d(2, 2)
        
        self.conv3 = ConvBlock(filters[1], filters[2])
        self.pool3 = nn.MaxPool2d(2, 2)
        
        self.conv4 = ConvBlock(filters[2], filters[3])
        self.pool4 = nn.MaxPool2d(2, 2)
        
        # Bottleneck
        self.conv5 = ConvBlock(filters[3], filters[4])
        
        # Decoder with attention
        self.up4 = nn.ConvTranspose2d(filters[4], filters[3], 2, stride=2)
        self.att4 = AttentionBlock(F_g=filters[3], F_l=filters[3], F_int=filters[2])
        self.conv_up4 = ConvBlock(filters[4], filters[3])
        
        self.up3 = nn.ConvTranspose2d(filters[3], filters[2], 2, stride=2)
        self.att3 = AttentionBlock(F_g=filters[2], F_l=filters[2], F_int=filters[1])
        self.conv_up3 = ConvBlock(filters[3], filters[2])
        
        self.up2 = nn.ConvTranspose2d(filters[2], filters[1], 2, stride=2)
        self.att2 = AttentionBlock(F_g=filters[1], F_l=filters[1], F_int=filters[0])
        self.conv_up2 = ConvBlock(filters[2], filters[1])
        
        self.up1 = nn.ConvTranspose2d(filters[1], filters[0], 2, stride=2)
        self.att1 = AttentionBlock(F_g=filters[0], F_l=filters[0], F_int=32)
        self.conv_up1 = ConvBlock(filters[1], filters[0])
        
        self.final = nn.Conv2d(filters[0], n_classes, kernel_size=1)
    
    def forward(self, x):
        # Encoder
        e1 = self.conv1(x)
        e2 = self.conv2(self.pool1(e1))
        e3 = self.conv3(self.pool2(e2))
        e4 = self.conv4(self.pool3(e3))
        
        # Bottleneck
        b = self.conv5(self.pool4(e4))
        
        # Decoder with attention
        d4 = self.up4(b)
        e4 = self.att4(g=d4, x=e4)
        d4 = torch.cat((e4, d4), dim=1)
        d4 = self.conv_up4(d4)
        
        d3 = self.up3(d4)
        e3 = self.att3(g=d3, x=e3)
        d3 = torch.cat((e3, d3), dim=1)
        d3 = self.conv_up3(d3)
        
        d2 = self.up2(d3)
        e2 = self.att2(g=d2, x=e2)
        d2 = torch.cat((e2, d2), dim=1)
        d2 = self.conv_up2(d2)
        
        d1 = self.up1(d2)
        e1 = self.att1(g=d1, x=e1)
        d1 = torch.cat((e1, d1), dim=1)
        d1 = self.conv_up1(d1)
        
        return self.final(d1)


# ============= UNet with Boundary Detection =============
# Auxiliary boundary detection for thin structures

class BoundaryUNet(nn.Module):
    """
    UNet with boundary detection branch
    Improves edge detection for thin wires
    """
    def __init__(self, in_channels=3, n_classes=1):
        super(BoundaryUNet, self).__init__()
        
        from model import UNet
        self.unet = UNet(in_channels, n_classes, bilinear=False)
        
        # Boundary detection branch
        self.boundary_conv = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1)
        )
    
    def forward(self, x):
        # Get intermediate features from UNet
        x1 = self.unet.inc(x)
        x2 = self.unet.down1(x1)
        x3 = self.unet.down2(x2)
        x4 = self.unet.down3(x3)
        x5 = self.unet.down4(x4)
        
        x = self.unet.up1(x5, x4)
        x = self.unet.up2(x, x3)
        x = self.unet.up3(x, x2)
        x = self.unet.up4(x, x1)
        
        # Segmentation output
        seg_output = self.unet.outc(x)
        
        # Boundary output from high-resolution features
        boundary_output = self.boundary_conv(x)
        
        return seg_output, boundary_output


if __name__ == '__main__':
    # Test models
    x = torch.randn(1, 3, 512, 512)
    
    print("Testing UNet++...")
    model1 = UNetPlusPlus(in_channels=3, n_classes=1, deep_supervision=False)
    out1 = model1(x)
    print(f"  Input: {x.shape}, Output: {out1.shape}")
    print(f"  Parameters: {sum(p.numel() for p in model1.parameters()):,}")
    
    print("\nTesting Attention UNet...")
    model2 = AttentionUNet(in_channels=3, n_classes=1)
    out2 = model2(x)
    print(f"  Input: {x.shape}, Output: {out2.shape}")
    print(f"  Parameters: {sum(p.numel() for p in model2.parameters()):,}")
    
    print("\nTesting Boundary UNet...")
    model3 = BoundaryUNet(in_channels=3, n_classes=1)
    seg_out, boundary_out = model3(x)
    print(f"  Input: {x.shape}")
    print(f"  Segmentation Output: {seg_out.shape}")
    print(f"  Boundary Output: {boundary_out.shape}")
    print(f"  Parameters: {sum(p.numel() for p in model3.parameters()):,}")

