from ._stage_aware_views import _StageAwareViewAblation


class nnUNetTrainerUMambaEncRTHD_StageAwareDecoder_SkipCalibration_IndependentWeights_150epochs(
    _StageAwareViewAblation
):
    """在完整三视图模型中仅取消同一层三个方向的 SS2D 参数共享。"""

    single_view = False
