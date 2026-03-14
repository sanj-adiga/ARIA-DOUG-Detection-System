import torch
import torch.nn as nn
from torchvision.models import vgg16, VGG16_Weights

class CSRNetLite(nn.Module):
    """
    CSRNet-style density regressor (lite).
    Output resolution is 1/4 of input, matching your density_maps created with downsample=4.
    """

    def __init__(self):
        super().__init__()

        # Frontend: VGG-like conv blocks with 2 pools total => output stride 4
        self.frontend = nn.Sequential(
            # block1
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # /2

            # block2
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # /4

            # block3 (no more pooling)
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True),

            # block4 (still no pooling)
            nn.Conv2d(256, 512, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(inplace=True),
        )

        # Backend: dilated convs (CSRNet idea) to increase receptive field without downsampling
        self.backend = nn.Sequential(
            nn.Conv2d(512, 512, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
        )

        # 1-channel density output
        self.head = nn.Conv2d(64, 1, 1)

    def forward(self, x):
        x = self.frontend(x)
        x = self.backend(x)
        x = self.head(x)
        return x

    def load_pretrained_frontend(self):
        """Load pretrained VGG-16 weights into the frontend conv layers."""
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
        vgg_features = list(vgg.features.children())

        # Map VGG-16 layers to our frontend layers (conv/relu only, skip VGG pools after block2)
        # VGG-16 features: block1(0-3) pool(4) block2(5-8) pool(9) block3(10-16) pool(17) block4(18-24) pool(25) block5(26-29)
        # Our frontend:    block1(0-3) pool(4) block2(5-8) pool(9) block3(10-15) block4(16-21)
        # VGG blocks 1-2 map directly. Block3 = VGG block3 (indices 10-15). Block4 = VGG block4 (indices 17-22, skipping VGG pool at 16).
        vgg_conv_indices = [0, 2, 5, 7, 10, 12, 14, 17, 19, 21]  # VGG conv layer indices
        our_conv_indices = [0, 2, 5, 7, 10, 12, 14, 16, 18, 20]  # our frontend conv layer indices

        frontend_children = list(self.frontend.children())
        for vgg_idx, our_idx in zip(vgg_conv_indices, our_conv_indices):
            frontend_children[our_idx].weight.data = vgg_features[vgg_idx].weight.data.clone()
            frontend_children[our_idx].bias.data = vgg_features[vgg_idx].bias.data.clone()
        print("Loaded pretrained VGG-16 weights into frontend.")
