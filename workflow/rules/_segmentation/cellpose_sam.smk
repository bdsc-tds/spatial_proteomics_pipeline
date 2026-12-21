# Cellpose-SAM (Cellpose 4, cpsam_v2) masks: cells on [nuclear, membrane, 0] and nuclei on [nuclear, 0, 0], two eval
# calls per overlapping chunk of the image, stitched by centroid. Runs in the cellpose-sam env (own torch +
# torchvision, CUDA 12). Settings, percentiles and counts go to params.json. Quantified in quantify_cells.smk

# variables defined in other .smk files:
# os, np, tifffile: imported in Snakefile
# results:       defined in Snakefile
# script:        defined in Snakefile
# GPU_PARTITION: defined in Snakefile
# GPU_EXTRA:     defined in Snakefile

cellpose_sam_dir = results("segmentation/cellpose_sam/{sample_id}/")
cellpose_sam_config = config["segmentation"]["cellpose_sam"]

rule segmentation_cellpose_sam:
    input:
        script=script("_segmentation/cellpose_sam_segmentation.py"),
        # from prepare_segmentation_input
        # ancient: a newer segmentation input (rebuilt for another method) does not redo existing masks
        image=ancient(results("image_preparation/{sample_id}/segmentation_input.ome.tif")),
    output:
        cells=cellpose_sam_dir + "cell_boundaries_mask.tif",
        nuclei=cellpose_sam_dir + "nuclei_boundaries_mask.tif",
        cytoplasm=cellpose_sam_dir + "cytoplasm_boundaries_mask.tif",
        params=cellpose_sam_dir + "params.json",
    params:
        model_dir=cellpose_sam_config["model_dir"],
        model=cellpose_sam_config.get("model", "cpsam_v2"),
        flow_threshold=cellpose_sam_config.get("flow_threshold", 0.4),
        cellprob_threshold=cellpose_sam_config.get("cellprob_threshold", 0.0),
        percentile_region=cellpose_sam_config.get("percentile_region", "image"),
        tile_norm_blocksize=cellpose_sam_config.get("tile_norm_blocksize", 0),
        batch_size=cellpose_sam_config.get("batch_size", 32),
        # None = no rescaling
        diameter_um=cellpose_sam_config.get("diameter_um"),
        chunk_px=cellpose_sam_config.get("chunk_px", 4096),
        overlap_px=cellpose_sam_config.get("overlap_px", 128),
    threads: 1
    resources:
        # both input planes, the stitched cell labels and nuclear pixels, then one derived mask at a time
        # (~20 B/px over a few GB of torch / CUDA and the per-chunk flows)
        runtime=480,
        mem=lambda wc, input: f"{16 + 20 * np.prod(tifffile.TiffFile(input.image).series[0].shape[-2:]) / 1e9:.0f}G"
            if os.path.exists(input.image) else '130G',
        partition=GPU_PARTITION,
        slurm_extra=GPU_EXTRA,
    log:
        cellpose_sam_dir + "logs/segmentation_cellpose_sam.log"
    container:
        config["containers"]["pixi"]
    shell:
        """
        {PX} -e cellpose-sam python -u {input.script} \
        --image {input.image} \
        --model_dir {params.model_dir} \
        --model {params.model} \
        --flow_threshold {params.flow_threshold} \
        --cellprob_threshold {params.cellprob_threshold} \
        --percentile_region {params.percentile_region} \
        --tile_norm_blocksize {params.tile_norm_blocksize} \
        --batch_size {params.batch_size} \
        --diameter_um {params.diameter_um} \
        --chunk_px {params.chunk_px} \
        --overlap_px {params.overlap_px} \
        --out_cells {output.cells} \
        --out_nuclei {output.nuclei} \
        --out_cytoplasm {output.cytoplasm} \
        --out_params {output.params} \
        &> {log}
        """
