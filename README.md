# Spatial proteomics pipeline

A [Snakemake](https://snakemake.readthedocs.io/) workflow for multiplexed spatial proteomics images
(CODEX / PhenoCycler, COMET / Lunaphore, …). For each sample it prepares the image, segments cells,
quantifies every marker per cell and, when the same slide was also run on 10x Xenium, aligns the
proteomics DAPI to the Xenium DAPI and matches the cells of both modalities.

The pipeline is technology-agnostic: everything technology-specific (image format, channel names,
pixel size, which channels to segment on) is read from the image or set per panel in
`experiments.yml`.

## Data layout

Raw images, one per sample folder:

```
{raw}/{tissue}/{panel}/{donor}/{sample}/{sample}.{qptiff|ome.tiff|...}
```

e.g. `codex/raw/lung/human_IO60_metabolism/donor_01/sample_01/sample_01.qptiff`.
Sample folders without an image yet (e.g. only a crop geojson) are ignored. The image may also sit
in a subfolder of the sample folder, e.g. Xenium protein data, where the sample folder is the Xenium
output folder and the image is the multi-file OME-TIFF opened through
`morphology_focus/ch0000_dapi.ome.tif` (see `_image_ext` below).

The sample ID used throughout is `tissue/panel/donor/sample`. All results go to a `processed/`
folder next to `raw/` (`output_path` in the config), one folder per analysis:

```
processed/
  image_preparation/{sample_id}/                    channels.csv, dapi.ome.tif, segmentation_input.ome.tif, logs/
  background_subtraction/{sample_id}/               image.ome.tiff, markers.csv, markerout.csv, logs/
  segmentation/{seg_method}/{sample_id}/            *_boundaries_mask.tif, feature_table.csv, *_boundaries.geojson, logs/  (mesmer, cellpose, cellpose_sam, instanseg, virtues)
  segmentation/cellpose/{sample_id}/                + diameters.json (cell and nucleus diameters used, estimated or from the config)
  segmentation/cellpose_sam/{sample_id}/            + params.json (Cellpose version, settings, normalization percentiles, cell counts)
  segmentation/virtues/{sample_id}/                 + image_1um.npy, channel_stats.csv (cell mask only, no nuclei / cytoplasm)
  segmentation/virtues/panels/{panel}/              marker_embeddings.pt, standardization.csv
  xenium_alignment/insitupy/max_width_{max_width}/{sample_id}/  affine_matrix.csv, local_refinement/control_points.csv, {seg_method}_cell_matches.csv, figures/, logs/
  cell_type_annotation/{ct_method}/{seg_method}/{sample_id}/  cell_types.csv, logs/  (tacit; also xenium_{seg} for 10x's cells)
  dimensionality_reduction/{dr_method}/{seg_method}/{sample_id}/  cell_embeddings.h5, logs/  (virtues, kronos2; also xenium_{seg} for 10x's cells)
  dimensionality_reduction/xenium_{seg}/{sample_id}/  cell_boundaries_mask.tif, cell_ids.csv (10x's cells as a label mask)
  snkmt.db                                          run monitoring database
```

### Xenium data

The Xenium steps (alignment to Xenium, and cell types / embeddings of 10x's own cells for Xenium
protein data) read the outputs of [xenium_analysis_pipeline](https://github.com/bdsc-tds/xenium_analysis_pipeline):
raw Xenium runs in `{xenium raw}/{tissue}/{panel}/{donor}/{sample}/` and its segmentations in
`processed/segmentation/{segmentation}/...` next to that `raw/` folder.

## Setup

The pipeline is designed to run on HPC clusters and has been tested with SLURM. Every rule runs
inside one Apptainer image that holds the pixi environments.

1. Install the `snakemake` and `default` environments locally:
   ```bash
   pixi install -e snakemake -e default
   ```
2. Fetch the VirTues source (git submodule) and build the container from `pixi.toml` / `pixi.lock`
   (a SLURM job, up to 4 h). The image is written to `resources/pixi.sif` (or `OUTPUT_DIR`), which
   must match `containers: pixi:` in the config:
   ```bash
   git submodule update --init
   sbatch reproducibility/build_container.sh
   ```
   Changes to `pixi.toml` only reach the rules after the image is rebuilt.
3. Adapt `profiles/slurm/config.v8+.yaml` to your cluster (CPU partition, folders to bind into the
   container), or keep your own copy of the profile (see [Running](#running)).

## Configuration

One folder per dataset, holding a `config.yml`, an `experiments.yml` and the per-panel tables. Start
from the template in [config/example/](config/example/); the folder can live anywhere, since every
path in it is read relative to `config.yml` (see [config/README.md](config/README.md)).

### config.yml

`output_path`, the container, the `run:` switches and method settings (segmentation / alignment
methods, model folders, Cellpose models and diameters, matching distance, GPU partitions). Only the
segmentation methods listed in `segmentation: methods` need a settings block. Each step after segmentation runs
on every segmentation method unless its block has a `seg_methods:` list (`cell_type_annotation: tacit:`,
`cell_type_annotation: virtues:`, `dimensionality_reduction: kronos2:` / `virtues:`).

Cellpose's `diameter_um` / `nuclear_diameter_um` take a number (µm) or `auto`. With `auto` the diameter is
estimated once per sample by the size models of the configured Cellpose models on the 8 crops of 500 µm with the most nuclear
signal; the median over the crops, clamped to `auto_diameter_range_um` / `auto_nuclear_diameter_range_um`, is
passed to SPACEc as a fixed diameter for the whole image. The values used are written to
`segmentation/cellpose/{sample_id}/diameters.json`.

Cellpose-SAM (`cellpose_sam`, Cellpose 4, `cpsam_v2` by default) has one output head, so cells and nuclei come from
two eval calls on one loaded model: `[nuclear, membrane, 0]` and `[nuclear, 0, 0]`. Whole slides are cut into
chunks of `chunk_px` overlapping by `overlap_px`; each chunk keeps the objects whose centroid lies in its own part of
the overlap, with no seam merging. Every chunk is scaled with the 1-99 percentiles of the whole image (Cellpose's `lowhigh`), unless
`tile_norm_blocksize` > 0. No diameter is needed (`diameter_um: null`). The settings, percentiles and counts are
written to `segmentation/cellpose_sam/{sample_id}/params.json`.

Xenium segmentations can be added as segmentation methods `xenium_{seg}` (e.g. `xenium_10x_5um`), for samples
with a Xenium run. The 10x cells are warped onto the proteomics image grid outside the pipeline; the pipeline
imports them (`import_xenium_mask`, which checks the size and labels) and quantifies, labels and embeds them
like any other mask. Add `xenium` to `segmentation: methods` and fill `segmentation: xenium:`:
`segmentations` (Xenium segmentation folder names), `mask_file` (path template of the warped
`{cell,nuclei,cytoplasm}_boundaries_mask.tif` and `cell_ids.csv` (`label, cell_id`) of each sample, with `{name}`
for these file names and `{segmentation}`, `{sample_id}` or `{sample}` (last level of the id)) and `samples` (sample ids or names; empty = every sample with a Xenium
run). These methods are left out of the Xenium alignment plots (they are 10x cells already).

### experiments.yml

The samples, as tissue → panel → donor → `[samples]`. Keys starting with `_` are metadata:

```yaml
_base_path: /path/to/codex/raw                 # raw images
_xenium_base_path: /path/to/xenium/raw         # optional: Xenium runs of the same slides
lung:
  human_IO60_metabolism:
    _technology: codex
    _image_ext: qptiff                          # image file extension in each sample folder
    _pixel_size_um: 0.5073566                   # fallback when the image carries no pixel size
    _nuclear_channels: [DAPI]                   # nuclear signal for segmentation; the first one is used for alignment
    _membrane_channels: [Pan-Cytokeratin, E-cadherin, CD45, Vimentin, CD31, SMA]   # whole-cell signal for segmentation
    _background_subtraction: false              # COMET only
    donor_01: [sample_01]                       # donor: [samples]
```

`_image_ext` is how the image path inside the sample folder ends: an extension (`qptiff`,
`ome.tiff`), optionally behind a subfolder (`images/ome.tiff`), or a full file name
(`morphology_focus/ch0000_dapi.ome.tif` for Xenium). Exactly one file must match.

#### Creating / updating experiments.yml

The file can be written by hand, or generated from the raw data folder with `update-experiments`
(before the first run and whenever new samples arrive):

```bash
pixi run update-experiments --config <dataset folder>/config.yml --dry-run   # show changes
pixi run update-experiments --config <dataset folder>/config.yml             # write them
```

(first time, when experiments.yml does not exist yet, also pass `--base_path <raw>` and optionally
`--xenium_base_path <xenium raw>`). The script:

- adds new tissues / panels / donors / samples and never overwrites what is already there, so
  hand-edited panel metadata and comments are kept;
- gives a new panel a block of `_` keys set to `null` (or a copy of another panel's with
  `--panel_template <panel>`); the pipeline refuses to run until they are filled in;
- previews which Xenium run each sample will be aligned to;
- reports samples whose image disappeared (removed only with `--prune`).

Images and Xenium runs are located when the pipeline starts, with Xenium runs expected as
`{_xenium_base_path}/{tissue}/{panel}/{donor}/{sample}/`. A sample is matched to the run whose donor
contains its donor and whose donor or sample contains its sample (case-insensitive, `-` ≡ `_`, whole
`_`-separated tokens); samples with no match or several matches get no alignment.

## Running

```bash
./run.sh --configfile <dataset folder>/config.yml -n     # dry run: list the jobs
./run.sh --configfile <dataset folder>/config.yml        # run
./run.sh --configfile <dataset folder>/config.yml <rule or output file>   # only that target
```

Without `--configfile`, `config/config.yml` is used: it is not tracked by git, so symlink your dataset's
config there first (`ln -sfn /abs/path/to/<dataset folder>/config.yml config/config.yml`; not a hard link or
copy, since paths in it are resolved relative to the real file). `run.sh` loads Apptainer (from an environment
module if it is not on `PATH`), starts Snakemake from the `snakemake` pixi environment with the SLURM
profile (one job per rule, cluster-generic executor) and `--sdm apptainer`, and stores the monitoring
database in `{output_path}/snkmt.db`. The profile is `profiles/slurm/`, unless `--profile <folder>` is
passed or `SNAKEMAKE_PROFILE` is set, so a cluster-specific copy can be kept outside the repository.

The GPU rules (Mesmer, Cellpose, Cellpose-SAM, InstanSeg, VirTues, KRONOS2) run on the partitions set under `gpu:` in the config
(set `gpu: available: false` to run them on CPUs).

## Steps

| Switch (`run:`) | Rules | What it does |
|---|---|---|
| `image_preparation` | `prepare_dapi`, `prepare_segmentation_input` | Writes the channel table, a DAPI image for alignment and a two-channel (nuclear, membrane) segmentation input from the raw image. |
| `background_subtraction` | `background_subtraction` | COMET only: subtracts the autofluorescence channels with [backsub](https://pypi.org/project/backsub/), and all later steps read the subtracted image. |
| `segmentation` | `segmentation_{method}` / `import_xenium_mask`, `quantify_cells`, `mask_to_geojson_{method}` | Segments cells with each method in `segmentation: methods` (Mesmer, Cellpose 3, Cellpose-SAM, InstanSeg, VirTues; Xenium segmentations imported as `xenium_{seg}`) and writes masks, per-cell mean intensities of every channel and GeoJSON outlines. |
| `xenium_alignment` | `align_to_xenium_insitupy`, `refine_alignment_insitupy`, `plot_alignment` | Registers the proteomics DAPI onto the Xenium DAPI with [insitupy](https://github.com/SpatialPathology/InSituPy) (affine), optionally refines it locally (one residual shift per tile, thin-plate spline between them; `xenium_alignment: insitupy: refine`) and matches cells to Xenium cells (samples with a Xenium run only). |
| `cell_type_annotation` | `tacit`, `plot_tacit`, `tacit_xenium`, `plot_tacit_xenium` | Assigns cell types with TACIT to every segmentation method's cells, and to 10x's own cells for Xenium samples, once per signature of the panel (`signatures/{panel}.csv`, `signatures/{panel}_{name}.csv`): `cell_type_annotation/tacit/{seg_method}/{sample_id}/{signature}/`. |
| `cell_type_annotation` | `virtues_cell_types`, `virtues_cell_types_xenium` | Assigns VirTues cell types (majority class of each cell's pixels in the VirTues segmentation head's cell type logits, None suppressed) to every segmentation method's cells, and to 10x's own cells for Xenium samples. |
| `dimensionality_reduction` | `{dr_method}_embeddings`, `xenium_cell_mask`, `{dr_method}_embeddings_xenium` | Computes per-cell embeddings with VirTues and/or KRONOS2 for every segmentation method's cells, and for 10x's own cells on Xenium samples. |

**VirTues** ([bunnelab/virtues](https://github.com/bunnelab/virtues)) needs an A100 GPU and a
`virtues/{panel}.csv` next to the dataset config mapping each channel to its protein (`channel_name,
uniprot_id`, blank = not used; DAPI as Histone H3 P68431). The weights and ESM-2 are downloaded to
`segmentation: virtues: model_dir` on first use. The per-panel channel mean / std come from every sample run, or from a
fixed list set in `segmentation: virtues: standardization_samples` (sample names, from all experiments): then
adding samples does not change the statistics or redo VirTues on the samples already done. Every panel run
needs at least one of these samples.

**KRONOS2** ([MahmoodLab/KRONOS2](https://huggingface.co/MahmoodLab/KRONOS2)) needs a `kronos2/{panel}.csv`
next to the dataset config mapping each channel to a KRONOS2 marker (`channel_name, kronos2_marker`, blank =
not used; names from `marker_metadata.csv` in the model folder). The model is gated: request access on
Hugging Face, then download it once to `dimensionality_reduction: kronos2: model_dir`:
```bash
export CONDA_OVERRIDE_CUDA=12.9
pixi run -e gpu hf auth login    # read token
pixi run -e gpu hf download MahmoodLab/KRONOS2 --exclude "demo_image/*" --local-dir <model_dir>
```

A switched-off step is not loaded: later steps read its existing outputs as plain input files, so it
is never re-run (Snakemake stops with a missing input error if they do not exist yet). Background
subtraction is the exception: its switch also chooses the image every step reads.

## Extending

Rule files build paths with two helpers of `workflow/Snakefile`: `results("segmentation/...")` for outputs and
logs under `output_path`, `script("_segmentation/x.py")` for scripts under `workflow/scripts/`.

- **New panel / technology:** put the images in `{raw}/{tissue}/{panel}/{donor}/{sample}/`, run
  `update-experiments` and fill in the new panel's `_` keys. qptiff and OME-TIFF are read by
  `workflow/scripts/utils/readwrite.py`; another format only needs support there.
- **New segmentation method:** add `workflow/rules/_segmentation/<method>.smk` with a
  `segmentation_<method>` rule writing `cell_`, `nuclei_` and `cytoplasm_boundaries_mask.tif` (int32, tiled,
  compressed, all labelled with the cell id, see `scripts/_segmentation/label_masks.py`) on the grid of the
  image to `segmentation/<method>/{sample_id}/`, and list the method in `segmentation: methods`.
  Quantification, GeoJSON, cell types and embeddings pick it up (rules on `{seg_method}`). A method with whole
  cells only gets `"compartments": ["cell"]` in `SEG_METHOD_INFO` (`workflow/Snakefile`), as VirTues does.
- **New dataset:** copy `config/example/` to a folder of your own and adapt `output_path`,
  `_base_path`, the panel tables and the switches (see [config/README.md](config/README.md)).

## Repository layout

```
run.sh                                   launch the pipeline on SLURM
pixi.toml, pixi.lock                     environments (default, spacec, tacit, gpu, snakemake)
reproducibility/                         container definition and build script
profiles/slurm/config.v8+.yaml           Snakemake SLURM profile
config/example/                          template dataset config: config.yml, experiments.yml, panel tables
workflow/
  Snakefile                              samples, helpers, run switches, rule all
  rules/<topic>.smk                      includes + run switch -> rules map
  rules/_<topic>/<method>.smk            the rules, ending with the step's _all rule
  rules/_segmentation/quantify_cells.smk quantify_cells / mask_to_geojson of every segmentation method
  scripts/_<topic>/                      one argparse script per rule
  scripts/utils/                         experiments.yml handling, image reading, alignment helpers
```

## Known limitations

- Xenium runs are matched to samples by donor and sample name (see above); data whose names do not
  contain each other may need an explicit mapping.
- The Xenium steps expect the folder layout of xenium_analysis_pipeline (see [Xenium data](#xenium-data)).

## License

This project is licensed under the terms of the [MIT License](LICENCE).

## Citation

If you use this pipeline in your research, please cite it using the metadata in [CITATION.cff](CITATION.cff).
