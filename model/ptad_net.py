"""
PTADNet: anomaly detection & classification on BrokenChairs180k.

Dual-depth variant: ref (3DGS-rendered depth) and query (DA3-predicted depth)
share the same modality, so the per-modality BN branches now separate the two
depth SOURCES rather than depth-vs-RGB; everything else is unchanged from the
PTAD_v2 design doc (异常检测与分类.md).

Architecture
------------
ref (3DGS depth, pseudo-RGB) ─┐                ┌─ BN branch 0 ─┐
                              ├─→ shared ResNet18 ─┤             ├─→ f1..f4
query (DA3 depth, pseudo-RGB) ┘  (shared convs)  └─ BN branch 1 ─┘
        ↓ (per scale)
proj_ref / proj_qry: 1x1 conv -> 64-d shared space
        ↓
concat[ |a-b| , a*b , cos ] -> 129 channels x 4 scales
        ↓
FPN (lateral 129->256 + top-down fusion)
        ↓
p1 [B, 256, 56, 56]
        ↓
 ┌──────────────┼──────────────────┐
 out_conv → anomaly_map (1,h,w)   GAP/GMP → type head (5 classes)
 └── concat 3650-d ──┐
                     ├─→ cls_layer  → binary logits
                     └─→ bbox_layer → x,y,w,h
        ↓
MaskDecoder (U-Net): query = p1 + f1 -> 224x224 anomaly-region mask
        ↓
ROI head: ROIAlign(p1, boxes) -> type logits (refines type_acc)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.ops import roi_align

# anomaly type vocabulary — verified against the real annotations (20k
# sample scan, balanced): missing / damaged / rotate / position / swapped.
# info_*.json stores the type string in config.type; anything unknown maps
# to -1 and is ignored by the CE loss via ignore_index.
ANOMALY_TYPES = ["missing", "damaged", "rotate", "position", "swapped"]
TYPE_TO_INDEX = {t: i for i, t in enumerate(ANOMALY_TYPES)}
NUM_TYPES = len(ANOMALY_TYPES)


# ---------------------------------------------------------------------------
# Backbone: shared convs, per-modality BatchNorm
# ---------------------------------------------------------------------------
class ModalityBN(nn.Module):
    """One BatchNorm2d per modality: conv weights shared, BN statistics
    independent so the two very different feature distributions (depth
    pseudocolor vs RGB) do not fight each other."""

    def __init__(self, num_features, num_modality=2):
        super().__init__()
        self.num_modality = num_modality
        self.bns = nn.ModuleList(
            nn.BatchNorm2d(num_features) for _ in range(num_modality)
        )

    def forward(self, x, modality):
        return self.bns[modality](x)


class SharedResNet18(nn.Module):
    """ResNet18 whose convolution weights are shared between the two input
    modalities while every BatchNorm keeps separate running statistics."""

    def __init__(self, pretrained=True):
        super().__init__()
        backbone = models.resnet18(
            weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        )

        self.conv1 = backbone.conv1
        self.bn1 = ModalityBN(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = backbone.maxpool

        self.layer1 = self._convert_stage(backbone.layer1)
        self.layer2 = self._convert_stage(backbone.layer2)
        self.layer3 = self._convert_stage(backbone.layer3)
        self.layer4 = self._convert_stage(backbone.layer4)

    @staticmethod
    def _convert_stage(stage):
        """Swap every BatchNorm2d of a residual stage for a 2-branch ModalityBN,
        warm-starting affine params from the pretrained values."""
        for name, child in stage.named_children():
            if isinstance(child, nn.BatchNorm2d):
                mbn = ModalityBN(child.num_features)
                for bn in mbn.bns:
                    bn.weight.data.copy_(child.weight.data)
                    bn.bias.data.copy_(child.bias.data)
                setattr(stage, name, mbn)
            else:
                SharedResNet18._convert_stage(child)
        return stage

    def forward(self, x, modality):
        x = self.conv1(x)
        x = self.bn1(x, modality)
        x = self.relu(x)
        x = self.maxpool(x)

        f1 = self._stage(self.layer1, x, modality)      # 64,  1/4
        f2 = self._stage(self.layer2, f1, modality)     # 128, 1/8
        f3 = self._stage(self.layer3, f2, modality)     # 256, 1/16
        f4 = self._stage(self.layer4, f3, modality)     # 512, 1/32
        return f1, f2, f3, f4

    @staticmethod
    def _stage(stage, x, modality):
        for block in stage:
            identity = x
            out = block.conv1(x)
            out = block.bn1(out, modality)
            out = block.relu(out)
            out = block.conv2(out)
            out = block.bn2(out, modality)
            if block.downsample is not None:
                identity = block.downsample[0](x)
                identity = block.downsample[1](identity, modality)
            out = out + identity
            x = block.relu(out)
        return x


# ---------------------------------------------------------------------------
# Cross-modal interaction (129 channels per scale)
# ---------------------------------------------------------------------------
class CrossModalInteraction(nn.Module):
    """Project both modalities into a shared 64-d space, then fuse
    |a-b| (magnitude+direction of difference), a*b (correlation) and the raw
    cosine map into 129 channels.  Unlike the baseline's plain cosine the
    information is not collapsed to 1-d and stays recoverable."""

    def __init__(self, in_ch):
        super().__init__()
        self.proj_ref = nn.Conv2d(in_ch, 64, 1)
        self.proj_qry = nn.Conv2d(in_ch, 64, 1)

    def forward(self, f_r, f_q):
        a = self.proj_ref(f_r)
        b = self.proj_qry(f_q)
        cos = F.cosine_similarity(a, b, dim=1, eps=1e-6).unsqueeze(1)
        d = torch.cat([torch.abs(a - b), a * b, cos], dim=1)  # [B,129,H,W]
        return d


# ---------------------------------------------------------------------------
# MaskDecoder: lightweight U-Net for the anomaly-region mask
# ---------------------------------------------------------------------------
class MaskDecoder(nn.Module):
    """U-Net over p1 (256ch, 56x56) + f1 (64ch, 56x56), up-sampled back to the
    full 224x224 resolution with skip connections to higher-res features."""

    def __init__(self, in_ch=256 + 64, mid_ch=128, out_size=224):
        super().__init__()
        self.out_size = out_size
        self.entry = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, 3, padding=1),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
        )
        self.up2 = nn.ConvTranspose2d(mid_ch, mid_ch // 2, 2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(mid_ch // 2 + 128, mid_ch // 2, 3, padding=1),
            nn.BatchNorm2d(mid_ch // 2),
            nn.ReLU(inplace=True),
        )
        self.up3 = nn.ConvTranspose2d(mid_ch // 2, mid_ch // 4, 2, stride=2)
        self.dec3 = nn.Sequential(
            nn.Conv2d(mid_ch // 4 + 64, mid_ch // 4, 3, padding=1),
            nn.BatchNorm2d(mid_ch // 4),
            nn.ReLU(inplace=True),
        )
        self.final = nn.Sequential(
            nn.Conv2d(mid_ch // 4, mid_ch // 8, 3, padding=1),
            nn.BatchNorm2d(mid_ch // 8),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch // 8, 1, 1),
        )

    def forward(self, p1, f1, f2, f3):
        # query path: p1 + f1 (both 1/4 = 56x56)
        x = self.entry(torch.cat([p1, f1], dim=1))          # 128, 56
        # upsample to 1/8 (112), skip: f2
        x = self.up2(x)                                      # 64, 112
        x = self.dec2(torch.cat([x, F.interpolate(
            f2, size=x.shape[-2:], mode="bilinear", align_corners=False)], dim=1))
        # upsample to 1/2? No: 112 -> 224 (= input size), skip: f1
        x = self.up3(x)                                      # 32, 224
        x = self.dec3(torch.cat([x, F.interpolate(
            f1, size=x.shape[-2:], mode="bilinear", align_corners=False)], dim=1))
        x = self.final(x)                                    # [B,1,224,224]
        # guard: output the full input resolution (224) regardless of how the
        # skip math rounded; caller compares against 224x224 GT masks.
        if x.shape[-2] != self.out_size:
            x = F.interpolate(x, size=(self.out_size, self.out_size),
                              mode="bilinear", align_corners=False)
        return x


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------
class PTADNet(nn.Module):
    def __init__(self, pretrained=True, num_types=5, topk=64):
        super().__init__()
        self.backbone = SharedResNet18(pretrained)
        self.topk = topk

        # cross-modal interaction, one per scale
        self.inter1 = CrossModalInteraction(64)
        self.inter2 = CrossModalInteraction(128)
        self.inter3 = CrossModalInteraction(256)
        self.inter4 = CrossModalInteraction(512)

        # FPN over the 129-channel interaction maps
        self.lateral4 = nn.Conv2d(129, 256, 1)
        self.lateral3 = nn.Conv2d(129, 256, 1)
        self.lateral2 = nn.Conv2d(129, 256, 1)
        self.lateral1 = nn.Conv2d(129, 256, 1)

        self.smooth3 = nn.Conv2d(256, 256, 3, padding=1)
        self.smooth2 = nn.Conv2d(256, 256, 3, padding=1)
        self.smooth1 = nn.Conv2d(256, 256, 3, padding=1)

        # anomaly score map (per-pixel anomaly degree)
        self.out_conv = nn.Conv2d(256, 1, 1)

        # binary classification + bbox regression heads over the combined
        # 3650-d feature: top-k pixel scores (k=64) + global mean of p1
        # channels (256) + global max of p1 channels (256)... doc says
        # 64 + 256 + 256 = 576; keep flexible and rely on LazyLinear
        self.cls_layer = nn.Sequential(
            nn.LazyLinear(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 1),
        )
        self.bbox_layer = nn.Sequential(
            nn.LazyLinear(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 4),
        )

        # type head on GAP+GMP of p1 -> 256+256 = 512
        self.type_layer = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_types),
        )

        # mask decoder (U-Net) over p1 + f1
        self.mask_decoder = MaskDecoder()

        # ROI head: refine the type prediction on ROIAlign(p1, box)
        self.roi_head = nn.Sequential(
            nn.Linear(256 * 7 * 7, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(1024, num_types),
        )

    # ------------------------------------------------------------------
    def _fpn(self, d1, d2, d3, d4):
        p4 = self.lateral4(d4)
        p3 = self.smooth3(self.lateral3(d3) + F.interpolate(
            p4, scale_factor=2, mode="bilinear", align_corners=False))
        p2 = self.smooth2(self.lateral2(d2) + F.interpolate(
            p3, scale_factor=2, mode="bilinear", align_corners=False))
        p1 = self.smooth1(self.lateral1(d1) + F.interpolate(
            p2, scale_factor=2, mode="bilinear", align_corners=False))
        return p1

    # ------------------------------------------------------------------
    def forward(self, ref, query, rois=None):
        """ref, query: [B,3,224,224].  rois: optional [K,5] (idx, x1,y1,x2,y2)
        in absolute coords of the 56x56 p1 grid, used by the ROI head when
        GT boxes are available (training).  Returns a dict."""
        B = ref.shape[0]

        f1r, f2r, f3r, f4r = self.backbone(ref, 0)
        f1q, f2q, f3q, f4q = self.backbone(query, 1)

        d1 = self.inter1(f1r, f1q)
        d2 = self.inter2(f2r, f2q)
        d3 = self.inter3(f3r, f3q)
        d4 = self.inter4(f4r, f4q)

        p1 = self._fpn(d1, d2, d3, d4)                      # [B,256,56,56]
        p1 = F.interpolate(p1, size=(56, 56), mode="bilinear", align_corners=False)

        # anomaly map from p1
        anomaly_map = self.out_conv(p1)                     # [B,1,56,56]

        # ---- combined cls feature: topk scores + GAP + GMP --------------
        scores = anomaly_map.view(B, -1)                    # [B,3136]
        topk_scores, _ = torch.topk(scores, self.topk, dim=1)  # [B,64]
        gap = F.adaptive_avg_pool2d(p1, 1).flatten(1)       # [B,256]
        gmp = F.adaptive_max_pool2d(p1, 1).flatten(1)       # [B,256]
        feat = torch.cat([topk_scores, gap, gmp], dim=1)    # [B,576]

        logit = self.cls_layer(feat)                        # [B,1]
        pred_bbox = self.bbox_layer(feat)                   # [B,4]

        # ---- type head (global) ----------------------------------------
        type_feat = torch.cat([gap, gmp], dim=1)            # [B,512]
        type_logits = self.type_layer(type_feat)            # [B,5]

        # ---- mask decoder ----------------------------------------------
        pred_mask_logits = self.mask_decoder(p1, f1q, f2q, f3q)  # [B,1,224,224]

        # ---- ROI head ---------------------------------------------------
        roi_type_logits = None
        if rois is not None and rois.numel() > 0:
            pooled = roi_align(
                p1, rois, output_size=(7, 7),
                spatial_scale=1.0, aligned=True,
            )                                               # [K,256,7,7]
            roi_type_logits = self.roi_head(pooled.flatten(1))  # [K,5]

        return {
            "anomaly_map": anomaly_map,          # [B,1,56,56]
            "logit": logit,                      # [B,1]
            "pred_bbox": pred_bbox,              # [B,4] xywh (normalized)
            "type_logits": type_logits,          # [B,5]
            "pred_mask": pred_mask_logits,       # [B,1,224,224] logits
            "roi_type_logits": roi_type_logits,  # [K,5] or None
            "p1": p1,                            # [B,256,56,56] (for ROI head)
        }

    # ------------------------------------------------------------------
    @staticmethod
    def boxes_to_rois(boxes_xywh, p1_size=56):
        """Convert normalized xywh boxes [B,4] to roi_align format
        [K,5] with absolute coords on the p1 grid."""
        rois = []
        for i, b in enumerate(boxes_xywh):
            if b[2] <= 0 or b[3] <= 0:
                continue
            x1 = (b[0] - b[2] / 2) * p1_size
            y1 = (b[1] - b[3] / 2) * p1_size
            x2 = (b[0] + b[2] / 2) * p1_size
            y2 = (b[1] + b[3] / 2) * p1_size
            rois.append(torch.tensor([i, x1, y1, x2, y2], device=b.device))
        if not rois:
            return None
        return torch.stack(rois, dim=0)

    # ------------------------------------------------------------------
    def roi_head_forward(self, out, rois):
        """Run the ROI head on stored p1 features (used at eval time when
        forward() already ran without rois).  out must contain 'p1'."""
        if "p1" not in out:
            raise KeyError("out dict must contain 'p1' for roi_head_forward")
        pooled = roi_align(out["p1"], rois, output_size=(7, 7),
                           spatial_scale=1.0, aligned=True)
        return self.roi_head(pooled.flatten(1))


if __name__ == "__main__":
    model = PTADNet(pretrained=False)
    ref = torch.randn(2, 3, 224, 224)
    qry = torch.randn(2, 3, 224, 224)
    out = model(ref, qry)
    for k, v in out.items():
        print(k, None if v is None else v.shape)
