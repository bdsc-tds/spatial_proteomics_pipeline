"""Segment nuclei and cells with InstanSeg on the prepared segmentation input.

The input is the two-channel image written by prepare_segmentation_input: "nuclear" and "membrane", each already
the max projection of the panel's nuclear / membrane channels. InstanSeg's fluorescence_nuclei_and_cells model
(channel-invariant) segments nuclei and whole cells in one pass with InstanSeg.eval_medium_image: the image is
rescaled to the model's pixel size, percentile-normalised once over the whole image, run tile by tile on the GPU,
stitched on the CPU and rescaled back to the input grid.
Only the three label masks are kept, all labelled with the cell id: InstanSeg's own nucleus / cell ids are not
used, its nuclear pixels are relabelled with the cell they fall in by save_label_masks, as for Mesmer and
Cellpose. Per-cell features are computed by quantify_cells on all channels.
"""

import argparse
import gc
import os
import sys
import warnings

import numpy as np

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(script_dir, "../utils/"))
from label_masks import save_label_masks
from readwrite import SEGMENTATION_MEMBRANE, SEGMENTATION_NUCLEAR, MultiplexImage

warnings.filterwarnings("ignore")


def optional_number(value):
    """Config value that may be null / None: None keeps the model's default."""
    return None if value in ("None", "null", "") else float(value)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help=f"segmentation input (OME-TIFF, channels {SEGMENTATION_NUCLEAR!r} and {SEGMENTATION_MEMBRANE!r})")
    parser.add_argument("--model_dir", required=True, help="folder holding (or receiving) the downloaded InstanSeg models")
    parser.add_argument("--model", required=True, help="InstanSeg model predicting nuclei and cells (e.g. fluorescence_nuclei_and_cells)")
    parser.add_argument("--tile_size", type=int, default=512, help="tile size (px, at the model's pixel size)")
    parser.add_argument("--batch_size", type=int, default=4, help="tiles per GPU batch")
    parser.add_argument("--normalisation_subsampling", type=int, default=4, help="every n-th pixel per axis for the normalisation percentiles")
    parser.add_argument("--min_size", type=optional_number, default=None, help="smallest object kept (px); None: model default")
    parser.add_argument("--seed_threshold", type=optional_number, default=None, help="seed probability threshold; None: model default")
    parser.add_argument("--fg_threshold", type=optional_number, default=None, help="foreground probability threshold; None: model default")
    parser.add_argument("--out_cells", required=True)
    parser.add_argument("--out_nuclei", required=True)
    parser.add_argument("--out_cytoplasm", required=True)
    return parser.parse_args()


def main():
    args = parse_args()

    # InstanSeg reads its model folder from the environment when it downloads / loads a model; its default is
    # inside the package, read-only in the container
    os.makedirs(args.model_dir, exist_ok=True)
    os.environ["INSTANSEG_BIOIMAGEIO_PATH"] = os.path.abspath(args.model_dir)

    import torch
    from instanseg import InstanSeg
    from instanseg.utils.utils import _filter_kwargs

    # report whether torch sees the GPU (InstanSeg silently falls back to CPU otherwise)
    use_gpu = torch.cuda.is_available()
    print(f"torch {torch.__version__}, CUDA available: {use_gpu}")

    # load the model (downloaded into model_dir on first use); it must predict both nuclei and cells
    model = InstanSeg(args.model, device="cuda" if use_gpu else "cpu", verbosity=1)
    if not model.instanseg.cells_and_nuclei:
        sys.exit(f"InstanSeg model {args.model!r} does not predict both nuclei and cells")
    print(f"model {args.model}: pixel size {model.instanseg.pixel_size} µm/px")

    # postprocessing arguments: the model's defaults, overridden by the configured values
    postprocessing = {"resolve_cell_and_nucleus": True, "cleanup_fragments": True}
    for key in ("min_size", "seed_threshold", "fg_threshold"):
        if getattr(args, key) is not None:
            postprocessing[key] = getattr(args, key)
    # InstanSeg silently drops the arguments its model does not take: fail on them instead
    dropped = set(postprocessing) - set(_filter_kwargs(model.instanseg, postprocessing))
    if dropped:
        sys.exit(f"InstanSeg model {args.model!r} does not take the arguments {sorted(dropped)}")
    print(f"postprocessing: {postprocessing}")

    # both planes of the segmentation input, as (C, Y, X) float32, and the pixel size
    with MultiplexImage(args.image) as img:
        pixel_size = img.pixel_size_um
        print(f"channels: {img.channel_names}, pixel size: {pixel_size} µm/px")
        if pixel_size is None:
            sys.exit(f"{args.image} carries no pixel size; InstanSeg needs it to rescale to the model's pixel size")
        image = np.stack([img.read_channel(c).astype(np.float32, copy=False)
                          for c in (SEGMENTATION_NUCLEAR, SEGMENTATION_MEMBRANE)])
    print(f"image: {image.shape}")

    # segment: tiled on the GPU, stitched on the CPU, labels rescaled to the input grid; (1, 2, Y, X) = nuclei, cells
    labels = model.eval_medium_image(
        image,
        pixel_size=pixel_size,
        normalise=True,
        normalisation_subsampling_factor=args.normalisation_subsampling,
        tile_size=args.tile_size,
        batch_size=args.batch_size,
        target="all_outputs",
        rescale_output=True,
        return_image_tensor=False,
        **postprocessing,
    )
    del image
    gc.collect()
    # peak GPU memory, to size tile_size x batch_size
    if use_gpu:
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")

    # cell labels and nuclear pixels; InstanSeg's nucleus ids are not used
    cells = labels[0, 1].numpy().astype(np.int32)
    in_nucleus = labels[0, 0].numpy() > 0
    del labels
    gc.collect()

    # QC counts: cells without a nucleus (kept, with an empty nucleus and the whole cell as cytoplasm) and
    # nuclear pixels outside any cell (dropped by save_label_masks: they have no cell id to carry)
    # (label counts with bincount, not np.unique, which would sort a copy of the mask)
    n_cells = np.count_nonzero(np.bincount(cells.ravel())[1:])
    nuclear_labels = cells[in_nucleus]
    n_with_nucleus = np.count_nonzero(np.bincount(nuclear_labels)[1:])
    n_outside = np.count_nonzero(nuclear_labels == 0)
    del nuclear_labels
    print(f"cells: {n_cells}, without a nucleus: {n_cells - n_with_nucleus} "
          f"({(n_cells - n_with_nucleus) / max(n_cells, 1):.1%}); nuclear pixels outside any cell: {n_outside}")

    # write the three masks, all labelled with the cell id
    save_label_masks(cells, in_nucleus, args.out_cells, args.out_nuclei, args.out_cytoplasm)


if __name__ == "__main__":
    main()
