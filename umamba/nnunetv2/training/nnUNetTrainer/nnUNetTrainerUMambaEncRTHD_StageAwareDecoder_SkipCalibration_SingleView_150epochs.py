from ._stage_aware_views import _StageAwareViewAblation


class nnUNetTrainerUMambaEncRTHD_StageAwareDecoder_SkipCalibration_SingleView_150epochs(
    _StageAwareViewAblation
):
    """单视图沿深度轴平均投影，扫描后沿该轴广播。"""

    single_view = True
