import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import config


def setup_srm(channels=3):
    kernels = torch.tensor([
        [[0,0,0,0,0],[0,0,0,0,0],[0,1,-2,1,0],[0,0,0,0,0],[0,0,0,0,0]],
        [[0,0,0,0,0],[0,-1,2,-1,0],[0,2,-4,2,0],[0,-1,2,-1,0],[0,0,0,0,0]],
        [[-1,2,-2,2,-1],[2,-6,8,-6,2],[-2,8,-12,8,-2],[2,-6,8,-6,2],[-1,2,-2,2,-1]]
    ], dtype=torch.float32)

    kernels[0] /= 2.0
    kernels[1] /= 4.0
    kernels[2] /= 12.0

    w = kernels.view(3, 1, 5, 5).repeat(1, channels, 1, 1)
    conv = nn.Conv2d(channels, 3, 5, padding=2, bias=False)

    with torch.no_grad():
        conv.weight.copy_(w)

    conv.weight.requires_grad_(False)
    return conv


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16, spatial_kernel=7):
        super().__init__()
        hidden = max(channels // reduction, 1)

        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
        )
        self.spa = nn.Conv2d(2, 1, spatial_kernel, padding=spatial_kernel // 2, bias=False)

    def forward(self, x):
        b, c, h, w = x.shape

        avg = F.adaptive_avg_pool2d(x, 1).view(b, c)
        mx = F.adaptive_max_pool2d(x, 1).view(b, c)
        att_c = torch.sigmoid(self.mlp(avg) + self.mlp(mx)).view(b, c, 1, 1)
        x = x * att_c

        avg_s = torch.mean(x, dim=1, keepdim=True)
        max_s, _ = torch.max(x, dim=1, keepdim=True)
        att_s = torch.sigmoid(self.spa(torch.cat([avg_s, max_s], dim=1)))

        return x * att_s


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, use_cbam=config.USE_CBAM):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.cbam = CBAM(out_ch) if use_cbam else nn.Identity()

    def forward(self, x):
        x = self.conv(x)
        return self.cbam(x)


def ensure_nchw(feats, chs):
    cnt_last = sum(int(f.dim() == 4 and f.shape[-1] == c) for f, c in zip(feats, chs))
    cnt_ch = sum(int(f.dim() == 4 and f.shape[1] == c) for f, c in zip(feats, chs))

    if cnt_last > cnt_ch:
        feats = [f.permute(0, 3, 1, 2).contiguous() for f in feats]

    return feats


class DualSwinUnet(nn.Module):
    """
    Dual Swin encoders (RGB + SRM) -> U-Net decoder
    + segmentation + edge head + fake/real classification
    """

    def __init__(self, model_name=config.SWIN_VERSION, pretrained=True):
        super().__init__()
        self.srm_conv = setup_srm()

        self.encoder_rgb = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3),
            img_size=config.IMG_SIZE,
            output_fmt='NCHW'
        )
        self.encoder_srm = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3),
            img_size=config.IMG_SIZE,
            output_fmt='NCHW'
        )

        self.stage_channels = self.encoder_rgb.feature_info.channels()
        chs = self.stage_channels

        self.red1 = nn.Conv2d(chs[0] * 2, chs[0], 1)
        self.red2 = nn.Conv2d(chs[1] * 2, chs[1], 1)
        self.red3 = nn.Conv2d(chs[2] * 2, chs[2], 1)
        self.red4 = nn.Conv2d(chs[3] * 2, chs[3], 1)

        self.bottleneck = ConvBlock(chs[3], chs[3])

        self.up4 = nn.ConvTranspose2d(chs[3], chs[2], 2, 2)
        self.dec4 = ConvBlock(chs[2] + chs[2], chs[2])

        self.up3 = nn.ConvTranspose2d(chs[2], chs[1], 2, 2)
        self.dec3 = ConvBlock(chs[1] + chs[1], chs[1])

        self.up2 = nn.ConvTranspose2d(chs[1], chs[0], 2, 2)
        self.dec2 = ConvBlock(chs[0] + chs[0], chs[0])

        self.up1 = nn.ConvTranspose2d(chs[0], chs[0] // 2, 2, 2)
        self.dec1 = ConvBlock(chs[0] // 2, chs[0] // 2)

        self.up0 = nn.ConvTranspose2d(chs[0] // 2, chs[0] // 4, 2, 2)
        self.dec0 = ConvBlock(chs[0] // 4, chs[0] // 4)

        self.mask_head = nn.Conv2d(chs[0] // 4, 1, 1)
        self.edge_head = nn.Conv2d(chs[0] // 4, 1, 1)

        self.ds4_head = nn.Conv2d(chs[2], 1, 1)
        self.ds3_head = nn.Conv2d(chs[1], 1, 1)
        self.ds2_head = nn.Conv2d(chs[0], 1, 1)

        # classification head rahe gi
        cls_in = chs[0] // 2
        self.cls_fc = nn.Linear(cls_in, 2)

    def forward(self, x):
        with torch.no_grad():
            srm = self.srm_conv(x)

        fr = self.encoder_rgb(x)
        fs = self.encoder_srm(srm)

        fr = ensure_nchw(fr, self.stage_channels)
        fs = ensure_nchw(fs, self.stage_channels)

        f1 = self.red1(torch.cat([fr[0], fs[0]], dim=1))
        f2 = self.red2(torch.cat([fr[1], fs[1]], dim=1))
        f3 = self.red3(torch.cat([fr[2], fs[2]], dim=1))
        f4 = self.red4(torch.cat([fr[3], fs[3]], dim=1))

        b = self.bottleneck(f4)

        d4 = self.up4(b)
        if d4.shape[-2:] != f3.shape[-2:]:
            d4 = F.interpolate(d4, size=f3.shape[-2:], mode='bilinear', align_corners=False)
        d4 = self.dec4(torch.cat([d4, f3], dim=1))

        d3 = self.up3(d4)
        if d3.shape[-2:] != f2.shape[-2:]:
            d3 = F.interpolate(d3, size=f2.shape[-2:], mode='bilinear', align_corners=False)
        d3 = self.dec3(torch.cat([d3, f2], dim=1))

        d2 = self.up2(d3)
        if d2.shape[-2:] != f1.shape[-2:]:
            d2 = F.interpolate(d2, size=f1.shape[-2:], mode='bilinear', align_corners=False)
        d2 = self.dec2(torch.cat([d2, f1], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(d1)

        d0 = self.up0(d1)
        d0 = self.dec0(d0)

        mask = self.mask_head(d0)
        edge = self.edge_head(d0)
        ds4 = self.ds4_head(d4)
        ds3 = self.ds3_head(d3)
        ds2 = self.ds2_head(d2)

        pooled = F.adaptive_avg_pool2d(d1, 1).view(d1.size(0), -1)
        logits = self.cls_fc(pooled)

        return {
            "mask": mask,
            "edge": edge,
            "ds4": ds4,
            "ds3": ds3,
            "ds2": ds2,
            "logits": logits
        }


SingleSwinUnet = DualSwinUnet