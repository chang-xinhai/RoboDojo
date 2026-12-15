"""Authentic commercial camera rig (D435i + 2x D405), stereo depth, and Spectral_r QA visualizer."""

from .rig_specs import CommercialCameraRigSpec, PinholeIntrinsics, RealSenseD405Spec, RealSenseD435iSpec

_LAZY_EXPORTS = {
    "CommercialCameraRenderer": ".rtx_renderer",
    "IsaacSimRTXRenderer": ".isaac_rtx_renderer",
    "TaskUSDAssetSpec": ".isaac_rtx_renderer",
    "ensure_isaac_sim_app": ".isaac_rtx_renderer",
    "QAVideoRecorder": ".qa_visualizer",
    "colorize_depth_spectral_r": ".qa_visualizer",
    "compose_qa_frame_1280x720": ".qa_visualizer",
    "align_depth_ir_to_color": ".stereo_depth",
    "compute_sgm_stereo_depth": ".stereo_depth",
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        import importlib

        mod = importlib.import_module(_LAZY_EXPORTS[name], __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CommercialCameraRenderer",
    "CommercialCameraRigSpec",
    "PinholeIntrinsics",
    "QAVideoRecorder",
    "RealSenseD405Spec",
    "RealSenseD435iSpec",
    "align_depth_ir_to_color",
    "colorize_depth_spectral_r",
    "compose_qa_frame_1280x720",
    "compute_sgm_stereo_depth",
]
