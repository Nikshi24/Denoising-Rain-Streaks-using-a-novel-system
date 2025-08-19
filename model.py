import torch.nn as nn
import torch
class SimpleUNet(nn.Module):
    def __init__(self):
        super(SimpleUNet, self).__init__()

        def conv_block(in_channels, out_channels):
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=1),
                nn.ReLU(),
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                nn.ReLU()
            )

        self.enc1 = conv_block(3, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = conv_block(64, 128)
        self.pool2 = nn.MaxPool2d(2)

        self.middle = conv_block(128, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = conv_block(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = conv_block(128, 64)

        self.final = nn.Conv2d(64, 3, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        m = self.middle(self.pool2(e2))
        d2 = self.dec2(torch.cat([self.up2(m), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.final(d1)
    

class PatchDiscriminator(nn.Module):
    def __init__(self, in_ch=3, features=[64,128,256,512]):
        super().__init__()
        layers = []
        prev = in_ch
        for feat in features:
            layers += [
                nn.Conv2d(prev, feat, 4, stride=2, padding=1),
                nn.BatchNorm2d(feat),
                nn.LeakyReLU(0.2, inplace=True)
            ]
            prev = feat
        layers += [nn.Conv2d(prev, 1, 4, padding=1)]   # output 1-channel “real/fake” map
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)