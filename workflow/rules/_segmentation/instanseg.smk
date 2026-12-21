# InstanSeg masks: nuclei and cells in one pass (fluorescence_nuclei_and_cells) from the nuclear + membrane signals.
# Runs in the gpu env (CUDA 12 torch, no flash-attn: any GPU of GPU_PARTITION). Quantified in quantify_cells.smk

# variables defined in other .smk files:
# os, np, tifffile: imported in Snakefile
# results:       defined in Snakefile
# script:        defined in Snakefile
# GPU_PARTITION: defined in Snakefile
# GPU_EXTRA:     defined in Snakefile

instanseg_dir = results("segmentation/instanseg/{sample_id}/")
instanseg_config = config["segmentation"]["instanseg"]

rule segmentation_instanseg:
    input:
        script=script("_segmentation/instanseg_segmentation.py"),
        # from prepare_segmentation_input
        # ancient: a newer segmentation input (rebuilt for another method) does not redo existing masks
        image=ancient(results("image_preparation/{sample_id}/segmentation_input.ome.tif")),
    output:
        cells=instanseg_dir + "cell_boundaries_mask.tif",
        nuclei=instanseg_dir + "nuclei_boundaries_mask.tif",
        cytoplasm=instanseg_dir + "cytoplasm_boundaries_mask.tif",
    params:
        model_dir=instanseg_config["model_dir"],
        model=instanseg_config["model"],
        tile_size=instanseg_config.get("tile_size", 512),
        batch_size=instanseg_config.get("batch_size", 4),
        normalisation_subsampling=instanseg_config.get("normalisation_subsampling", 4),
        # postprocessing overrides, None = the model's default
        min_size=instanseg_config.get("min_size"),
        seed_threshold=instanseg_config.get("seed_threshold"),
        fg_threshold=instanseg_config.get("fg_threshold"),
    threads: 1
    resources:
        # both input planes, InstanSeg's float32 labels rescaled to the input grid and the masks in memory
        # (CODEX 9280 x 11776 px: 11.6 GB MaxRSS, 1 CPU, 2 min; ~70 B/px over a few GB of torch / CUDA)
        runtime=240,
        mem=lambda wc, input: f"{16 + 70 * np.prod(tifffile.TiffFile(input.image).series[0].shape[-2:]) / 1e9:.0f}G"
            if os.path.exists(input.image) else '130G',
        partition=GPU_PARTITION,
        slurm_extra=GPU_EXTRA,
    log:
        instanseg_dir + "logs/segmentation_instanseg.log"
    container:
        config["containers"]["pixi"]
    shell:
        """
        {PX} -e gpu python -u {input.script} \
        --image {input.image} \
        --model_dir {params.model_dir} \
        --model {params.model} \
        --tile_size {params.tile_size} \
        --batch_size {params.batch_size} \
        --normalisation_subsampling {params.normalisation_subsampling} \
        --min_size {params.min_size} \
        --seed_threshold {params.seed_threshold} \
        --fg_threshold {params.fg_threshold} \
        --out_cells {output.cells} \
        --out_nuclei {output.nuclei} \
        --out_cytoplasm {output.cytoplasm} \
        &> {log}
        """
