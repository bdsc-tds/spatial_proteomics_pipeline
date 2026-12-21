# Mesmer (deepcell, via SPACEc) masks from the nuclear + membrane signals.
# Quantified in quantify_cells.smk

# variables defined in other .smk files:
# os, np, tifffile: imported in Snakefile
# results:       defined in Snakefile
# script:        defined in Snakefile
# GPU_PARTITION: defined in Snakefile
# GPU_EXTRA:     defined in Snakefile

mesmer_dir = results("segmentation/mesmer/{sample_id}/")

rule segmentation_mesmer:
    input:
        script=script("_segmentation/mesmer.py"),
        # from prepare_segmentation_input
        # ancient: a newer segmentation input (rebuilt for another method) does not redo existing masks
        image=ancient(results("image_preparation/{sample_id}/segmentation_input.ome.tif")),
    output:
        cells=mesmer_dir + "cell_boundaries_mask.tif",
        nuclei=mesmer_dir + "nuclei_boundaries_mask.tif",
        cytoplasm=mesmer_dir + "cytoplasm_boundaries_mask.tif",
    params:
        model_dir=config["segmentation"]["mesmer"]["model_dir"],
    #threads: gpu_threads(gpu=1, cpu=8)
    threads: 1
    resources:
        # both input planes and the masks in memory
        runtime=360,
        mem=lambda wc, input: f"{12 + 42 * np.prod(tifffile.TiffFile(input.image).series[0].shape[-2:]) / 1e9:.0f}G"
            if os.path.exists(input.image) else '130G',
        partition=GPU_PARTITION,
        slurm_extra=GPU_EXTRA,
    log:
        mesmer_dir + "logs/segmentation_mesmer.log"
    container:
        config["containers"]["pixi"]
    shell:
        """
        {PX} -e spacec python {input.script} \
        --image {input.image} \
        --model_dir {params.model_dir} \
        --out_cells {output.cells} \
        --out_nuclei {output.nuclei} \
        --out_cytoplasm {output.cytoplasm} \
        &> {log}
        """
