# 10x's cells of samples imaged on Xenium as a label mask in the segmentation methods' format, with their 10x
# cell_ids, for the embedding methods (their GPU environment cannot read SpatialData)

# variables defined in other .smk files:
# os:                imported in Snakefile
# xenium_ct_seg_dir: defined in Snakefile
# results:           defined in Snakefile
# script:            defined in Snakefile
# ct_xenium_seg:     wildcard, one of XENIUM_CT_SEGS (Snakefile)

# cell label mask (tiled TIFF) and label -> 10x cell_id table of one sample
rule xenium_cell_mask:
    input:
        script=script("_dimensionality_reduction/xenium_cell_mask.py"),
        # 10x cell labels and cell table of the ct_xenium_seg segmentation, read with read_xenium_sample
        cells=lambda wc: os.path.join(xenium_ct_seg_dir(wc.sample_id, wc.ct_xenium_seg), "cells.zarr.zip"),
    output:
        mask=results("dimensionality_reduction/xenium_{ct_xenium_seg}/{sample_id}/cell_boundaries_mask.tif"),
        cell_ids=results("dimensionality_reduction/xenium_{ct_xenium_seg}/{sample_id}/cell_ids.csv"),
    params:
        seg_dir=lambda wc: xenium_ct_seg_dir(wc.sample_id, wc.ct_xenium_seg),
    threads: 1
    resources:
        runtime=60,
        mem='48G',
    log:
        results("dimensionality_reduction/xenium_{ct_xenium_seg}/{sample_id}/logs/xenium_cell_mask.log")
    container:
        config["containers"]["pixi"]
    shell:
        """
        {PX} python -u {input.script} \
        --seg_dir {params.seg_dir} \
        --out_mask {output.mask} \
        --out_cell_ids {output.cell_ids} \
        &> {log}
        """
