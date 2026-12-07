

# backbones/__init__.py
####调用不同的backbone
def build_backbone(backbone_name: str):
    """
    根据名字动态导入backbone，并返回对应的类（而不是实例）。
    Args:
        backbone_name (str): backbone名字，例如 "convlstm"、"resnet" 等
    Returns:
        backbone_class: 可以实例化的类
    """                ###lower  小写的意思
    if backbone_name.lower() == "convlstm":
        # 相对导入模块
        try:
            from .convlstmblock.convlstmblock import ConvLSTMBlock as Backbone
        except ImportError:
            # 如果直接在 backbones 目录运行，这里可以回退到绝对导入
            from convlstmblock.convlstmblock import ConvLSTMBlock as Backbone

    elif backbone_name.lower() == "resnet":
        try:
            from .resnet.resnet import ResBlock as Backbone
        except ImportError:
            from resnet.resnet import ResBlock as Backbone

    elif backbone_name.lower() == "resnet_4":
        try:
            from .resnet_4.resnet_4 import ResStage50 as Backbone
        except ImportError:
            from resnet_4.resnet_4 import ResStage50 as Backbone

    elif backbone_name.lower() == "fasternet":
        try:
            from .fasternet.fasternet import PartialStage as Backbone
        except ImportError:
            from fasternet.fasternet import PartialStage as Backbone

    elif backbone_name.lower() == "biformer":
        try:
            from .biformer.biformer import BiFormerStage as Backbone
        except ImportError:
            from biformer.biformer import BiFormerStage as Backbone

    elif backbone_name.lower() == "mobilenetv2":
        try:
            from .mobilenet.mobilenetv2 import MobileStage as Backbone
        except ImportError:
            from mobilenet.mobilenetv2 import MobileStage as Backbone

    elif backbone_name.lower() == "pvtv2":
        try:
            from .PVTv2.PVTv2 import SingleStagePVTv2 as Backbone
        except ImportError:
            from PVTv2.PVTv2 import SingleStagePVTv2 as Backbone

    elif backbone_name.lower() == "swintrans":
        try:
            from .swintrans.swintrans import SingleStageSwinTransformer as Backbone
        except ImportError:
            from swintrans.swintrans import SingleStageSwinTransformer as Backbone

    elif backbone_name.lower() == "smt":
        try:
            from .SMT.SMT import SMTStage as Backbone
        except ImportError:
            from SMT.SMT import SMTStage as Backbone

    elif backbone_name.lower() == "mscan":
        try:
            from .MSCAN.MSCAN import MSCANStage as Backbone
        except ImportError:
            from MSCAN.MSCAN import MSCANStage as Backbone

    else:
        raise ValueError(f"Unsupported backbone: {backbone_name}")

    return Backbone
