# The re-implemented baselines against their authors' code

We re-implemented 24 methods and trained them all with one setup and without pretraining. They are the test subjects of the audit. This page compares each one with its authors' public code, read on 23 December 2026. U-Net, Attention U-Net and SegFormer-B0 follow the published design. The suffix "-style" marks 15 networks that keep the central idea of a method but are smaller or built differently from the published network, so their scores describe our versions. Four are our own assemblies of published parts, DANN keeps the published training principle, and the heatmap U-Net is a U-Net with a landmark output.

Size there is the number of parameters (millions) of the network built from the authors' code with its default configuration, one output channel or four landmarks and, where the code allows it, a 256 x 256 input. `analysis/official_params.py` builds these networks.

| Name here | Public code | Commit | Size there (M) | Size here (M) | What is the same and what differs |
|---|---|---|---:|---:|---|
| U-Net | original release in Caffe; size from milesial/Pytorch-UNet | `21d7850` | 31.04 | 31.04 | Same design. Padded convolutions and BatchNorm, as in the PyTorch version |
| Attention U-Net | ozan-oktay/Attention-Gated-Networks | `eee4881` | 6.47 (3D) | 31.39 | Same additive gates, in 2D and at full width. Gates on all four skips instead of three, no deep supervision and no projection after the gate |
| nnU-Net-style U-Net | MIC-DKFZ/nnUNet | `bfddec9` | 33.47 | 11.20 | Residual blocks, six stages instead of seven, width up to 320 instead of 512, no self-configuration |
| TransUNet-style | Beckschen/TransUNet | `02ef001` | 105.32 | 47.09 | Transformer of the same depth (12) at width 512 instead of 768, behind a plain convolutional encoder instead of ResNet-50 |
| Swin-Unet-style | HuCaoFighting/Swin-Unet | `f48f623` | 27.17 | 48.83 | Window 8 instead of 7, one stage with six blocks instead of two, bilinear upsampling instead of patch expanding |
| Swin UNETR-style | Project-MONAI/MONAI | package monai 1.6.2 | 25.14 | 7.96 | Same encoder width (48). No residual blocks on the skips and a lighter decoder |
| SegFormer-B0 | NVlabs/SegFormer | `65fa8cf` | 3.71 | 3.72 | Same encoder and decoder. One more 1 x 1 convolution before the output |
| UCTransNet-style | McGregorWwww/UCTransNet | `493bd81` | 66.49 | 34.69 | Self-attention over the pooled tokens of all skips instead of channel-wise cross-attention |
| VM-UNet-style | JCruan519/VM-UNet | `b87827e` | 27.43 | 13.35 | Widths 32 to 256 instead of 96 to 768, and one Mamba layer per scan direction |
| H-vmunet-style | wurenkai/H-vmunet | `f255cb4` | 8.97 | 4.58 | One second-order term per block instead of gated products of order two to five, four stages instead of six |
| MC-SSM-style | zymissy/CCViM | `10df105` | 32.16 | 3.43 | Clusters over the whole map around eight learned centres instead of clusters inside windows, widths 32 to 256 |
| SegFormer-B2 + boundary | NVlabs/SegFormer | `65fa8cf` | 27.35 | 24.83 | Our assembly. Same encoder, decoder width 256 instead of 768, boundary head added |
| DANN | training principle | - | - | 47.91 | Same gradient reversal and schedule, on our own encoder and decoders |
| DTNet-style | none found | - | - | 26.51 | Built from the paper, which is for 3D scans |
| SkullEngine-style | qinliuliuqin/Medical-Detection3d-Toolkit (landmark detector only) | `e3bd47d` | 0.55 (3D) | 15.18 | Mask, landmark and refinement stages in one 2D network |
| Hard-sharing multi-task | training principle | - | - | 66.14 | Our assembly. Shared encoder, one decoder per task |
| Swin multi-task | microsoft/Swin-Transformer (encoder) | `f82860b` | - | 10.04 | Our assembly. Encoder of width 48, two decoders with the cross-task attention of DTNet-style |
| HRNet-style | leoxiaobin/deep-high-resolution-net.pytorch | `6f69e46` | 28.54 | 12.12 | Same four resolutions at width 32. One set of units per stage instead of one, four and three, no bottleneck stage |
| SimCC-style | leeyegy/SimCC | `aa6e089` | 38.19 (ResNet-50) | 38.28 | Same two one-dimensional outputs, from a plain convolutional encoder, trained with our landmark loss |
| TokenPose-style | leeyegy/TokenPose | `ac939fa` | 6.67 (S) | 8.05 | Four cross-attention layers instead of 12 joint ones, and each token gives a coordinate instead of a heatmap |
| ViTPose-style | ViTAE-Transformer/ViTPose | `c050ed2` | 24.31 (S) | 3.26 | Plain transformer with 6 layers of width 192 instead of 12 of width 384 |
| PHD-Net-style | schobs/MediMarker | `63e0e3d` | 0.06 per landmark | 18.50 | Heatmap and displacement branches on a residual encoder with a feature pyramid, instead of a six-layer patch network |
| Separable U-Net + prior | MIRACLE-Center/YOLO_Universal_Anatomical_Landmark_Detection | `872530b` | 2.73 | 1.18 | Our assembly. The separable local network of GU2Net, with a learned position prior instead of its global network |
| U-Net heatmap regression | christianpayer/MedicalDataAugmentationTool-HeatmapRegression | `2056027` | - | 31.01 | U-Net of widths 64 to 1,024 instead of 128 throughout, heatmaps at 32 x 32 instead of 256 x 256 |
