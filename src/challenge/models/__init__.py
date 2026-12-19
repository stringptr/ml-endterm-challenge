from challenge.models.wrn import WideResNet
from challenge.models.cct import CCT
from challenge.models.vit import ViT

BUILDERS = {
    "wrn": lambda: WideResNet(depth=28, widen=4),
    "wrn10": lambda: WideResNet(depth=28, widen=10),
    "wrnx": lambda: WideResNet(depth=28, widen=4),
    "cct": CCT,
    "vit": ViT,
}


def build_model(name):
    return BUILDERS[name]()
