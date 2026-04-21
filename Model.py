import torch
import torch.nn as nn
from torchvision import models
from torchvision.models.feature_extraction import create_feature_extractor

def conv_block(in_filters, n_filters, n_convs):
    layers = []
    for i in range(n_convs):
        layers.append(nn.Conv2d(in_filters if i == 0 else n_filters, 
                                n_filters, 
                                kernel_size=3, 
                                stride=1, 
                                padding=1))
        layers.append(nn.BatchNorm2d(n_filters))
        layers.append(nn.ReLU(inplace=True))
    layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
    
    return nn.Sequential(*layers)

class EncoderDecoder(nn.Module):
    def __init__(self, in_channels=7):
        super().__init__()
        

        base_model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.first_conv = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            self.first_conv.weight[:, :3] = base_model.conv1.weight

        self.bn1 = base_model.bn1
        self.relu = base_model.relu
        self.maxpool = base_model.maxpool

        self.layer1 = base_model.layer1
        self.layer2 = base_model.layer2
        self.layer3 = base_model.layer3
        self.layer4 = base_model.layer4
        self.bottleneck = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.GroupNorm(8, 512),
            nn.ReLU(inplace=True)
        )

        self.up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv4 = nn.Sequential(
            nn.Conv2d(256 + 256, 256, kernel_size=3, padding=1),
            nn.GroupNorm(8, 256),
            nn.ReLU(inplace=True)
        )

        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv3 = nn.Sequential(
            nn.Conv2d(128 + 128, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.ReLU(inplace=True)
        )

        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride= 2)
        self.conv2 = nn.Sequential(
            nn.Conv2d(64 + 64, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True)
        )

        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)    # 56 -> 112
        self.conv1 = nn.Sequential(
            nn.Conv2d(32 + 64, 32, kernel_size=3, padding=1),             # cat с s1 (64 канала)
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True)
        )

        self.final_up = nn.Sequential(
            nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2), # 224 -> 448
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1) 
        )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def forward(self, x):
        x = self.first_conv(x)
        x = self.bn1(x)
        x = self.relu(x)

        s1 = x
        x = self.maxpool(x)

        s2 = self.layer1(x)
        s3 = self.layer2(s2)
        s4 = self.layer3(s3)
        s5 = self.layer4(s4)
        
        d4 = self.up4(s5)
        d4 = torch.cat([d4,s4], dim=1)
        d4 = self.conv4(d4)

        d3 = self.up3(d4)
        d3 = torch.cat([d3,s3], dim=1)
        d3 = self.conv3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2,s2], dim= 1)
        d2 = self.conv2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1,s1], dim=1 )
        d1 = self.conv1(d1)

        out = self.final_up(d1)
        
        return torch.sigmoid(out)