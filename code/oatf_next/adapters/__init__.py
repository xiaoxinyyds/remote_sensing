"""Single-SAR versions of our five comparison networks."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"vendor"/"maestro"))
METHODS = ("v21", "utae_segmask", "maestro", "rsff", "anysat")


def build(method, channels, classes, window, side, *, chunk=32, recompute=True):
    if set(channels) != {"s1", "s2"} or channels["s2"] != 10:
        raise ValueError(f"Expected one radar and one 10-band optical stream, got {channels}")
    if method == "v21":
        from .oatf import SingleRadarV21
        return SingleRadarV21(channels, classes, window, chunk, recompute)
    if method == "utae_segmask":
        from .segmask import MultisensorSegMask
        return MultisensorSegMask(channels, classes, window, chunk_size=chunk)
    if method == "maestro":
        from .maestro_dual import MaestroSegmentation
        return MaestroSegmentation(channels, classes, size="medium", tile_batch=1)
    if method == "rsff":
        from .rsff_dual import RSFFAdapted
        return RSFFAdapted(channels, classes, {"time_window":window, "rsff_input_size":side})
    if method == "anysat":
        from .anysat_dual import AnySatSegmentation
        return AnySatSegmentation(channels, classes, size="base", image_size=side, row_chunk=8)
    if method == "late_fusion":
        from ghana_baseline.models import GhanaBaseline
        return GhanaBaseline(dict(num_classes=classes, s1_channels=channels["s1"],
                                  s2_channels=channels["s2"], frame_chunk_size=chunk,
                                  checkpoint_spatial=recompute))
    raise ValueError(method)
