"""Segment cells and nuclei with Cellpose-SAM (Cellpose 4, cpsam_v2) on the prepared segmentation input.

The input is the two-channel image written by prepare_segmentation_input: "nuclear" and "membrane", each already
the max projection of the panel's nuclear / membrane channels. Cellpose-SAM takes up to three channels in any
order and has a single output head (one set of objects per image), so it runs on two inputs: [nuclear, membrane, 0]
for whole cells and [nuclear, 0, 0] for nuclei: two model.eval calls per chunk on one loaded model.

Whole slides do not fit in one eval call, so the image is cut into overlapping chunks (chunk_px, overlap_px). Each
chunk is segmented on its own and keeps the objects whose centroid falls in its core, i.e. the part of the chunk
closer to it than to its neighbours (the cores tile the image exactly). An object whose pixels are mostly taken
already by a neighbouring chunk's object is dropped (the same object seen by both chunks). No seam merging.

All chunks are scaled alike: the 1-99 percentiles of each channel are computed once on the whole image, or inside
the tissue only (percentile_region tissue: Otsu threshold of the smoothed log nuclear signal), on a strided
subsample, and passed to Cellpose as fixed bounds (normalize={"lowhigh": ...}) for every chunk; empty channels get
the bounds [0, 1] so they stay zero. With tile_norm_blocksize > 0 Cellpose's own per-block normalization runs on each
chunk instead.

Only the three label masks are kept, all labelled with the cell id: the nuclear objects' own ids are not used,
their pixels are relabelled with the cell they fall in by save_label_masks, as for the other methods. Per-cell
features are computed by quantify_cells on all channels. Settings, percentiles and counts go to a JSON file.
"""

import argparse
import gc
import importlib.metadata
import json
import os
import sys
import time
import warnings

import numpy as np

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(script_dir, "../utils/"))
from label_masks import save_label_masks
from readwrite import SEGMENTATION_MEMBRANE, SEGMENTATION_NUCLEAR, MultiplexImage

warnings.filterwarnings("ignore")

# pixels sampled per channel for the whole-image percentiles
PERCENTILE_SAMPLES = 1e7


def optional_number(value):
    """Config value that may be null / None: None keeps Cellpose's default."""
    return None if value in ("None", "null", "") else float(value)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help=f"segmentation input (OME-TIFF, channels {SEGMENTATION_NUCLEAR!r} and {SEGMENTATION_MEMBRANE!r})")
    parser.add_argument("--model_dir", required=True, help="folder holding (or receiving) the downloaded Cellpose-SAM weights")
    parser.add_argument("--model", required=True, help="Cellpose 4 model name (e.g. cpsam_v2, cpsam) or path to its weights")
    parser.add_argument("--flow_threshold", type=float, default=0.4, help="flow error threshold (higher = more, less regular masks)")
    parser.add_argument("--cellprob_threshold", type=float, default=0.0, help="cell probability threshold (higher = fewer masks in dim areas)")
    parser.add_argument("--percentile_region", choices=["image", "tissue"], default="image",
                        help="pixels the normalization percentiles are computed on: whole image or tissue only")
    parser.add_argument("--tile_norm_blocksize", type=int, default=0, help="0: whole-image 1-99 percentiles; >0: Cellpose's per-block normalization (px) on each chunk")
    parser.add_argument("--batch_size", type=int, default=32, help="256 x 256 network tiles per GPU batch")
    parser.add_argument("--diameter_um", type=optional_number, default=None, help="expected cell diameter (µm); None: no rescaling (models trained on 7.5-120 px)")
    parser.add_argument("--chunk_px", type=int, default=4096, help="chunk size (px) segmented at once")
    parser.add_argument("--overlap_px", type=int, default=128, help="overlap of neighbouring chunks (px), more than 2 cell diameters")
    parser.add_argument("--out_cells", required=True)
    parser.add_argument("--out_nuclei", required=True)
    parser.add_argument("--out_cytoplasm", required=True)
    parser.add_argument("--out_params", required=True, help="JSON with the settings, percentiles and counts")
    return parser.parse_args()


def chunk_grid(length, chunk, overlap):
    """Chunks (start, end) of one axis, overlapping by at least overlap, with their cores (core_start, core_end).

    The fewest chunks of at most chunk px that cover the axis, shrunk to equal sizes with overlaps of about overlap.
    A core boundary lies halfway through the overlap of two neighbouring chunks, so the cores tile the axis.
    """
    if chunk >= length:
        return [(0, length, 0, length)]
    n = int(np.ceil((length - overlap) / (chunk - overlap)))
    chunk = int(np.ceil((length + (n - 1) * overlap) / n))
    starts = [int(s) for s in np.floor(np.linspace(0, length - chunk, n))]
    ends = [s + chunk for s in starts]
    bounds = [0] + [(starts[i + 1] + ends[i]) // 2 for i in range(len(starts) - 1)] + [length]
    return [(s, e, bounds[i], bounds[i + 1]) for i, (s, e) in enumerate(zip(starts, ends))]


def global_lowhigh(nuclear, membrane, region, pixel_size, lower=1.0, upper=99.0):
    """1-99 percentiles of both planes on a strided subsample of about PERCENTILE_SAMPLES pixels, over the whole
    image or inside the tissue only; returns them and the fraction of the subsample used."""
    import cv2

    # strided subsample of both planes
    stride = max(1, int(np.sqrt(nuclear.size / PERCENTILE_SAMPLES)))
    small = {"nuclear": nuclear[::stride, ::stride], "membrane": membrane[::stride, ::stride]}
    keep = np.ones(small["nuclear"].shape, dtype=bool)

    # tissue: smoothed log nuclear signal (sigma 5 µm) above its Otsu threshold (OpenCV's Otsu takes uint8)
    if region == "tissue":
        sigma = 5 / (pixel_size * stride) if pixel_size else 10 / stride
        smooth = cv2.GaussianBlur(np.log1p(np.maximum(small["nuclear"], 0)).astype(np.float32), (0, 0), sigma)
        smooth_u8 = cv2.normalize(smooth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        threshold, _ = cv2.threshold(smooth_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        keep = smooth_u8 > threshold

    lowhigh = {name: [float(v) for v in np.percentile(plane[keep], [lower, upper])] for name, plane in small.items()}
    return lowhigh, float(keep.mean())


def segment(model, planes, normalize, args, diameter_px):
    """One Cellpose eval call on a (Y, X, 3) input built from up to three planes (None = empty channel)."""
    shape = next(p.shape for p in planes if p is not None)
    x = np.zeros((*shape, 3), dtype=np.float32)
    for c, plane in enumerate(planes):
        if plane is not None:
            x[..., c] = plane
    masks, _, _ = model.eval(
        x,
        channel_axis=-1,
        batch_size=args.batch_size,
        normalize=normalize,
        diameter=diameter_px,
        flow_threshold=args.flow_threshold,
        cellprob_threshold=args.cellprob_threshold,
    )
    return masks.astype(np.int32, copy=False)


def keep_core_objects(mask, core, taken):
    """Objects of a chunk mask whose centroid lies in core and that are not mostly in taken, relabelled 1..n.

    mask: chunk label mask. core: (y0, y1, x0, x1) in chunk coordinates. taken: boolean mask of chunk pixels already
    labelled by a neighbouring chunk. Returns the relabelled mask (0 elsewhere) and the number of objects kept.
    """
    from scipy import ndimage

    # labels present and their pixel counts
    counts = np.bincount(mask.ravel())
    labels = np.flatnonzero(counts)
    labels = labels[labels > 0]
    if labels.size == 0:
        return np.zeros_like(mask), 0

    # centroids inside the core
    centroids = np.floor(np.array(ndimage.center_of_mass(mask > 0, mask, labels))).astype(int)
    y0, y1, x0, x1 = core
    in_core = (centroids[:, 0] >= y0) & (centroids[:, 0] < y1) & (centroids[:, 1] >= x0) & (centroids[:, 1] < x1)

    # objects mostly covered by a neighbouring chunk's object already: the same object, kept there
    overlap = np.bincount(mask[taken], minlength=counts.size)
    duplicate = overlap[labels] > 0.5 * counts[labels]
    kept = labels[in_core & ~duplicate]

    # relabel the kept objects 1..n through a lookup table
    lut = np.zeros(counts.size, dtype=np.int32)
    lut[kept] = np.arange(1, kept.size + 1, dtype=np.int32)
    return lut[mask], kept.size


def main():
    args = parse_args()
    if args.overlap_px >= args.chunk_px:
        sys.exit(f"overlap_px ({args.overlap_px}) must be smaller than chunk_px ({args.chunk_px})")

    # Cellpose reads its model folder from the environment when it is imported
    os.makedirs(args.model_dir, exist_ok=True)
    os.environ["CELLPOSE_LOCAL_MODELS_PATH"] = os.path.abspath(args.model_dir)

    import torch
    from cellpose import io as cellpose_io
    from cellpose import models

    # Cellpose's progress messages to the log
    cellpose_io.logger_setup()

    # report whether torch sees the GPU (Cellpose silently falls back to CPU otherwise)
    use_gpu = torch.cuda.is_available()
    print(f"torch {torch.__version__}, CUDA available: {use_gpu}, cellpose {importlib.metadata.version('cellpose')}")

    # an unknown model name silently falls back to cpsam_v2 in Cellpose: fail instead
    if not os.path.exists(args.model) and args.model not in models.MODEL_NAMES:
        sys.exit(f"Cellpose model {args.model!r} is neither a file nor one of {models.MODEL_NAMES}")
    # weights in bfloat16 (Cellpose's default) only where the GPU supports it natively (Ampere or newer)
    use_bfloat16 = use_gpu and torch.cuda.is_bf16_supported(including_emulation=False)
    model = models.CellposeModel(gpu=use_gpu, pretrained_model=args.model, use_bfloat16=use_bfloat16)
    print(f"model: {model.pretrained_model} (backbone {model.backbone}), "
          f"{'bfloat16' if use_bfloat16 else 'float32'} on {torch.cuda.get_device_name() if use_gpu else 'CPU'}")

    # both planes of the segmentation input and the pixel size
    with MultiplexImage(args.image) as img:
        pixel_size = img.pixel_size_um
        print(f"channels: {img.channel_names}, pixel size: {pixel_size} µm/px")
        nuclear = img.read_channel(SEGMENTATION_NUCLEAR)
        membrane = img.read_channel(SEGMENTATION_MEMBRANE)
    height, width = nuclear.shape
    print(f"image: {height} x {width} px")

    # expected diameter in pixels (None: no rescaling)
    if args.diameter_um is not None and pixel_size is None:
        sys.exit(f"{args.image} carries no pixel size; it is needed to convert diameter_um to pixels")
    diameter_px = None if args.diameter_um is None else args.diameter_um / pixel_size

    # normalization: whole-image percentiles as fixed bounds for every chunk (empty channels [0, 1], so they stay 0),
    # or Cellpose's per-block normalization of each chunk
    lowhigh, region_fraction = None, None
    if args.tile_norm_blocksize > 0:
        normalize_cells = normalize_nuclei = {"normalize": True, "tile_norm_blocksize": args.tile_norm_blocksize}
    else:
        lowhigh, region_fraction = global_lowhigh(nuclear, membrane, args.percentile_region, pixel_size)
        print(f"1-99 percentiles ({args.percentile_region}, {region_fraction:.1%} of the image): {lowhigh}")
        normalize_cells = {"normalize": True, "lowhigh": [lowhigh["nuclear"], lowhigh["membrane"], [0.0, 1.0]]}
        normalize_nuclei = {"normalize": True, "lowhigh": [lowhigh["nuclear"], [0.0, 1.0], [0.0, 1.0]]}

    # chunk grid over both axes
    rows = chunk_grid(height, args.chunk_px, args.overlap_px)
    cols = chunk_grid(width, args.chunk_px, args.overlap_px)
    n_chunks = len(rows) * len(cols)
    print(f"{n_chunks} chunks ({len(rows)} x {len(cols)}) of up to {args.chunk_px} px, overlap {args.overlap_px} px")

    # stitched outputs: cell labels and nuclear pixels
    cells = np.zeros((height, width), dtype=np.int32)
    in_nucleus = np.zeros((height, width), dtype=bool)
    next_label, n_empty, tic = 0, 0, time.time()

    for i, (y0, y1, cy0, cy1) in enumerate(rows):
        for j, (x0, x1, cx0, cx1) in enumerate(cols):
            nuc, mem = nuclear[y0:y1, x0:x1], membrane[y0:y1, x0:x1]
            # skip chunks without signal (outside the tissue)
            if not nuc.any() and not mem.any():
                n_empty += 1
                continue

            # two eval calls: [nuclear, membrane, 0] for cells and [nuclear, 0, 0] for nuclei
            cell_mask = segment(model, (nuc, mem, None), normalize_cells, args, diameter_px)
            nuclear_mask = segment(model, (nuc, None, None), normalize_nuclei, args, diameter_px)

            # objects with their centroid in the chunk's core, not already kept by a neighbouring chunk
            core = (cy0 - y0, cy1 - y0, cx0 - x0, cx1 - x0)
            cells_view, nuclei_view = cells[y0:y1, x0:x1], in_nucleus[y0:y1, x0:x1]
            chunk_cells, n_cells = keep_core_objects(cell_mask, core, cells_view > 0)
            chunk_nuclei, _ = keep_core_objects(nuclear_mask, core, nuclei_view)
            del cell_mask, nuclear_mask

            # paste: new cell ids after the ones already used; pixels already labelled keep their label
            write = (chunk_cells > 0) & (cells_view == 0)
            cells_view[write] = chunk_cells[write] + next_label
            next_label += n_cells
            nuclei_view |= chunk_nuclei > 0
            print(f"chunk {i * len(cols) + j + 1}/{n_chunks} [{y0}:{y1}, {x0}:{x1}]: {n_cells} cells "
                  f"({time.time() - tic:.0f} s)", flush=True)

    del nuclear, membrane
    gc.collect()
    print(f"{next_label} cells, {n_empty} empty chunks skipped, {time.time() - tic:.0f} s")
    # peak GPU memory, to size chunk_px and batch_size
    peak_gpu_gb = torch.cuda.max_memory_allocated() / 1e9 if use_gpu else None
    if use_gpu:
        print(f"peak GPU memory: {peak_gpu_gb:.1f} GB")

    # QC counts: cells without a nucleus (kept, with an empty nucleus and the whole cell as cytoplasm) and
    # nuclear pixels outside any cell (dropped by save_label_masks: they have no cell id to carry)
    # (label counts with bincount, not np.unique, which would sort a copy of the mask)
    nuclear_labels = cells[in_nucleus]
    n_cells = np.count_nonzero(np.bincount(cells.ravel())[1:])
    n_with_nucleus = np.count_nonzero(np.bincount(nuclear_labels)[1:])
    n_outside = int(np.count_nonzero(nuclear_labels == 0))
    del nuclear_labels
    print(f"cells: {n_cells}, without a nucleus: {n_cells - n_with_nucleus} "
          f"({(n_cells - n_with_nucleus) / max(n_cells, 1):.1%}); nuclear pixels outside any cell: {n_outside}")

    # settings, percentiles and counts
    with open(args.out_params, "w") as f:
        json.dump({
            "cellpose_version": importlib.metadata.version("cellpose"),
            "model": args.model,
            "model_path": str(model.pretrained_model),
            "flow_threshold": args.flow_threshold,
            "cellprob_threshold": args.cellprob_threshold,
            "tile_norm_blocksize": args.tile_norm_blocksize,
            "percentile_region": args.percentile_region,
            "percentile_region_fraction": region_fraction,
            "lowhigh": lowhigh,
            "batch_size": args.batch_size,
            "diameter_um": args.diameter_um,
            "diameter_px": diameter_px,
            "pixel_size_um": pixel_size,
            "chunk_px": args.chunk_px,
            "overlap_px": args.overlap_px,
            "n_chunks": n_chunks,
            "n_empty_chunks": n_empty,
            "n_cells": int(n_cells),
            "n_cells_without_nucleus": int(n_cells - n_with_nucleus),
            "nuclear_pixels_outside_cells": n_outside,
            "peak_gpu_memory_gb": peak_gpu_gb,
        }, f, indent=2)

    # write the three masks, all labelled with the cell id
    save_label_masks(cells, in_nucleus, args.out_cells, args.out_nuclei, args.out_cytoplasm)


if __name__ == "__main__":
    main()
