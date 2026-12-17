"""表 5a 的两种对照。训练日程与优化器继承自同一 150 轮完整模型。"""

from nnunetv2.nets.UMambaEnc_RTHD import get_umamba_enc_rthd_3d_from_plans
from nnunetv2.nets.rthd_modules import TriViewVMambaBlock
from .nnUNetTrainerUMambaEncRTHD_StageAwareDecoder_SkipCalibration_150epochs import (
    nnUNetTrainerUMambaEncRTHD_StageAwareDecoder_SkipCalibration_150epochs,
)


class _StageAwareViewAblation(nnUNetTrainerUMambaEncRTHD_StageAwareDecoder_SkipCalibration_150epochs):
    single_view: bool

    @classmethod
    def build_network_architecture(cls, plans_manager, dataset_json, configuration_manager,
                                   num_input_channels, enable_deep_supervision=True):
        if len(configuration_manager.patch_size) != 3:
            raise NotImplementedError("View ablations require a 3D configuration.")

        # TriViewVMambaBlock allocates three SS2Ds whenever share_weights=False,
        # even in single-view mode. Use its one-module path for the axial scan.
        single = cls.single_view
        scan = {
            "view_mode": "single" if single else "tri",
            "share_weights": single,
            "scan_mode": "omni",
            "window_size": 8,
            "reconstruction_mode": "broadcast" if single else "gated",
            "cross_view_interaction": not single,
            "interaction_mode": "post",
            "interaction_type": "gate",
        }
        model = get_umamba_enc_rthd_3d_from_plans(
            plans_manager, dataset_json, configuration_manager, num_input_channels,
            deep_supervision=enable_deep_supervision,
            rthd_config_encoder={**scan, "use_local_window": True},
            rthd_config_decoder={**scan, "use_local_window": False},
            use_rthd_decoder=True,
            decoder_rthd_mode="partial",
            rthd_stages_decoder=[0, 1],
            use_skip_fusion_gate=True,
            skip_gate_stages=[0, 1],
            skip_gate_reduction=4,
            use_boundary_attention_head=False,
            use_frequency_refinement=False,
        )
        # rthd_modules.py otherwise substitutes an MLP when SS2D fails to import.
        blocks = [m for m in model.modules() if isinstance(m, TriViewVMambaBlock)]
        if not blocks or not all(b.using_real_ss2d for b in blocks):
            raise RuntimeError("View ablations require real SS2D. Check the vmamba import log.")
        return model
