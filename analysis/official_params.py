"""official_params.py REPOS NAME - build one network from its authors' code and print its size.
Run once per network (own process), so that modules of the same name do not mix.
Input: 256 x 256, one output channel or four landmarks where the code lets us choose them.
"""
import importlib, importlib.util, os, sys, types, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tvfix  # noqa: F401
import torch, torch.nn as nn
R, NAME = sys.argv[1], sys.argv[2]


def path(repo, *sub): p = os.path.join(R, repo, *sub); sys.path.insert(0, p); return p


def stub(name, **kw):
    parts = name.split('.')
    for i in range(1, len(parts) + 1):
        n = '.'.join(parts[:i])
        if n not in sys.modules: m = types.ModuleType(n); m.__path__ = []; sys.modules[n] = m
        if i > 1: setattr(sys.modules['.'.join(parts[:i - 1])], parts[i - 1], sys.modules[n])
    for k, v in kw.items(): setattr(sys.modules[name], k, v)


def mamba_stub():
    def scan(*a, **k): raise RuntimeError('size only')
    stub('mamba_ssm.ops.selective_scan_interface', selective_scan_fn=scan, selective_scan_ref=scan)
    stub('mamba_ssm.modules.mamba_simple', Mamba=None)


def yaml_cfg(p):
    import yaml
    class D(dict):
        __getattr__ = lambda s, k: s[k]
        def __setattr__(s, k, v): s[k] = v
    def w(x): return D({k: w(v) for k, v in x.items()}) if isinstance(x, dict) else [w(i) for i in x] if isinstance(x, list) else x
    return w(yaml.safe_load(open(p)))


def file_module(name, p):
    s = importlib.util.spec_from_file_location(name, p); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m


def unet():      # reference PyTorch version, the original is a Caffe model
    path('milesial_Pytorch-UNet'); from unet import UNet; return UNet(1, 1, bilinear=False), 'convolutions padded, BatchNorm'
def attn():
    p = path('ozan-oktay_Attention-Gated-Networks'); from models.networks.unet_CT_multi_att_dsv_3D import unet_CT_multi_att_dsv_3D as N
    return N(feature_scale=4, n_classes=1, in_channels=1), '3D, feature_scale 4'
def attn64():
    p = path('ozan-oktay_Attention-Gated-Networks'); from models.networks.unet_CT_multi_att_dsv_3D import unet_CT_multi_att_dsv_3D as N
    return N(feature_scale=1, n_classes=1, in_channels=1), '3D, feature_scale 1'
def transunet():
    p = path('Beckschen_TransUNet'); import networks.vit_seg_modeling as M
    c = M.CONFIGS['R50-ViT-B_16']; c.n_classes = 1; c.n_skip = 3; c.patches.grid = (16, 16); return M.VisionTransformer(c, img_size=256, num_classes=1), 'R50-ViT-B/16'
def swinunet():
    p = path('HuCaoFighting_Swin-Unet'); from networks.swin_transformer_unet_skip_expand_decoder_sys import SwinTransformerSys as N
    return N(img_size=224, patch_size=4, in_chans=3, num_classes=1, embed_dim=96, depths=[2, 2, 2, 2], num_heads=[3, 6, 12, 24], window_size=7), 'tiny, window 7, input 224'
def swinunetr():
    from monai.networks.nets import SwinUNETR as N
    return N(in_channels=1, out_channels=1, feature_size=48, spatial_dims=2, use_v2=False), 'MONAI, 2D, feature size 48'
def nnunet():
    path('MIC-DKFZ_dynamic-network-architectures'); from dynamic_network_architectures.architectures.unet import PlainConvUNet as N
    f = [32, 64, 128, 256, 512, 512, 512]
    return N(1, 7, f, nn.Conv2d, 3, [1, 2, 2, 2, 2, 2, 2], 2, 2, 2, conv_bias=True, norm_op=nn.InstanceNorm2d, norm_op_kwargs={'eps': 1e-5, 'affine': True}, nonlin=nn.LeakyReLU, nonlin_kwargs={'inplace': True}, deep_supervision=True), '2D plan for 256 x 256, 7 stages, width up to 512'
def _seg(v):
    from transformers import SegformerConfig as C, SegformerForSemanticSegmentation as N
    p = {'b0': dict(hidden_sizes=[32, 64, 160, 256], depths=[2, 2, 2, 2], decoder_hidden_size=256), 'b2': dict(hidden_sizes=[64, 128, 320, 512], depths=[3, 4, 6, 3], decoder_hidden_size=768)}[v]
    return N(C(num_channels=3, num_labels=1, **p))
def segb0(): return _seg('b0'), 'MiT-B0, decoder 256'
def segb2(): return _seg('b2'), 'MiT-B2, decoder 768'
def uctrans():
    p = path('McGregorWwww_UCTransNet'); stub('Config') if False else None
    from nets.UCTransNet import UCTransNet as N; import Config as C
    return N(C.get_CTranS_config(), n_channels=1, n_classes=1, img_size=256), 'base 64, 4 fusion layers'
def vmunet():
    mamba_stub(); path('JCruan519_VM-UNet'); from models.vmunet.vmunet import VMUNet as N; return N(3, 1, [2, 2, 2, 2], [2, 2, 2, 1], .2, None), 'ISIC configuration'
def hvmunet():
    mamba_stub(); path('wurenkai_H-vmunet'); from models.H_vmunet import H_vmunet as N; return N(num_classes=1, input_channels=3, c_list=[8, 16, 32, 64, 128, 256], split_att='fc', bridge=True, drop_path_rate=.4), 'ISIC configuration'
def ccvim():
    mamba_stub(); stub('selective_scan_cuda'); stub('selective_scan_cuda_oflex'); stub('mamba_ssm.ops.selective_scan_interface', mamba_inner_fn_no_out_proj=None); path('zymissy_CCViM'); c = open(os.path.join(R, 'zymissy_CCViM/configs/config_setting_isic17.py')).read()
    import re; print(re.search(r'model_config\s*=\s*\{.*?\}', c, re.S).group(0), file=sys.stderr)
    from models.CCViMUNet.CCViMUNet import LCVMUNet as N; return N(input_channels=3, num_classes=1, depths=[2, 2, 2, 2], depths_decoder=[2, 2, 2, 1], drop_path_rate=.2, load_ckpt_path=None), 'ISIC configuration'
def hrnet():
    path('leoxiaobin_deep-high-resolution-net.pytorch', 'lib'); m = file_module('pose_hrnet', os.path.join(R, 'leoxiaobin_deep-high-resolution-net.pytorch/lib/models/pose_hrnet.py'))
    c = yaml_cfg(os.path.join(R, 'leoxiaobin_deep-high-resolution-net.pytorch/experiments/coco/hrnet/w32_256x192_adam_lr1e-3.yaml')); c['MODEL']['NUM_JOINTS'] = 4; return m.PoseHighResolutionNet(c), 'W32, 4 keypoints'
def _simcc(y, f):
    m = file_module('m', os.path.join(R, 'leeyegy_SimCC/lib/models', f)); c = yaml_cfg(os.path.join(R, 'leeyegy_SimCC/experiments/coco', y)); c['MODEL']['NUM_JOINTS'] = 4; c['MODEL']['IMAGE_SIZE'] = [256, 256]; c['MODEL']['HEATMAP_SIZE'] = [64, 64]; c['MODEL'].setdefault('HEAD_INPUT', 4096); c['MODEL']['HEAD_INPUT'] = 4096; return m.get_pose_net(c, False)
def simcc_hr(): return _simcc('hrnet/simdr/nmt_w32_256x192_adam_lr1e-3.yaml', 'pose_hrnet.py'), 'HRNet-W32'
def simcc_r50(): return _simcc('resnet/simdr/original/' + sorted(f for f in os.listdir(os.path.join(R, 'leeyegy_SimCC/experiments/coco/resnet/simdr/original')) if 'res50_256' in f)[0], 'pose_resnet.py'), 'ResNet-50'
def _tok(y, f):
    import timm.layers; stub('timm.models.layers.weight_init', trunc_normal_=timm.layers.trunc_normal_); sys.modules['timm.models.layers'].trunc_normal_ = timm.layers.trunc_normal_
    path('leeyegy_TokenPose', 'lib', 'models'); path('leeyegy_TokenPose', 'lib'); m = importlib.import_module('models.' + f); c = yaml_cfg(os.path.join(R, 'leeyegy_TokenPose/experiments/coco/tokenpose', y)); c['MODEL']['NUM_JOINTS'] = 4; c['MODEL']['BASE_CHANNEL'] = c['MODEL'].get('BASE_CHANNEL', 32)
    return m.get_pose_net(c, False)
def tok_s(): return _tok('tokenpose_s_v1_256_192_patch43_dim192_depth12_heads8.yaml', 'pose_tokenpose_s'), 'TokenPose-S-v1'
def tok_b(): return _tok('tokenpose_b_256_192_patch43_dim192_depth12_heads8.yaml', 'pose_tokenpose_b'), 'TokenPose-B'
def phd():
    m = file_module('phd', os.path.join(R, 'schobs_MediMarker/models/PHD_Net.py')); return m.PHDNet('multi'), 'one landmark per network'
def phdres():
    m = file_module('phd', os.path.join(R, 'schobs_MediMarker/models/PHD_Net_Res.py')); return [getattr(m, n) for n in dir(m) if isinstance(getattr(m, n), type)], 'classes'
def gu2net():
    path('MIRACLE-Center_YOLO_Universal_Anatomical_Landmark_Detection', 'universal_landmark_detection'); from model.networks.gln import GLN as N; from model.networks.u2net import U2Net as L
    return N(L, {'in_channels': [1], 'out_channels': [4]}, {'scale_factor': .25, 'kernel_size': 3, 'dilations': [1, 2, 5, 2, 1]}), 'local separable U-Net and global dilated network'
def vitpose_s():
    class Reg:
        def register_module(self, *a, **k): return lambda c: c
    b = os.path.join(R, 'ViTAE-Transformer_ViTPose/mmpose/models/backbones/vit.py'); src = open(b).read().replace('from ..builder import BACKBONES', 'BACKBONES = __import__("builtins").REG').replace('from .base_backbone import BaseBackbone', 'BaseBackbone = nn.Module').replace('from timm.models.layers import', 'from timm.layers import')
    import builtins; builtins.REG = Reg(); g = {'__name__': 'vit'}; exec(compile(src, b, 'exec'), g)
    v = g['ViT'](img_size=(256, 256), patch_size=16, embed_dim=384, depth=12, num_heads=12, ratio=1, mlp_ratio=4, qkv_bias=True, drop_path_rate=.1)
    h = nn.Sequential(nn.ConvTranspose2d(384, 256, 4, 2, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(), nn.ConvTranspose2d(256, 256, 4, 2, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(), nn.Conv2d(256, 4, 1))
    return nn.ModuleList([v, h]), 'ViTPose-S, the smallest in the repository, decoder of its configuration'
def skull():
    path('qinliuliuqin_Medical-Detection3d-Toolkit'); from detection3d.network import vdnet as V; return V.Net(1, 5), '3D V-Net detector'
n, note = globals()[NAME]()
if isinstance(n, list): print(n); sys.exit()
print(json.dumps({'name': NAME, 'params_M': round(sum(p.numel() for p in n.parameters()) / 1e6, 2), 'note': note}))
