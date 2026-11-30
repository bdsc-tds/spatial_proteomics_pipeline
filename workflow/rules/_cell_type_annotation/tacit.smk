# TACIT cell type annotation per segmentation method (one rule on {seg_method}), then plots over all samples
# (one rule per method). Samples imaged on Xenium also get TACIT on 10x's own protein intensities
# (one xenium_{seg} folder per cell_type_annotation: xenium_segmentation entry)

# variables defined in other .smk files:
# os:                imported in Snakefile
# sys:               imported in Snakefile
# CONFIG_PATH:       defined in Snakefile
# SAMPLES:           defined in Snakefile
# SAMPLE_IDS:        defined in Snakefile
# xenium_ct_seg_dir: defined in Snakefile
# xenium_ct_targets: defined in Snakefile
# results:           defined in Snakefile
# script:            defined in Snakefile
# XENIUM_CT_SEGS:    defined in Snakefile
# XENIUM_CT_SAMPLE_IDS: defined in Snakefile
# step_seg_methods:  defined in Snakefile
# seg_targets:       defined in Snakefile
# seg_samples:       defined in Snakefile

TACIT = config["cell_type_annotation"]["tacit"]


def tacit_signature(sample_id):
    """Signature CSV of the sample's panel: signatures/{panel}.csv next to the dataset config."""
    return os.path.join(os.path.dirname(CONFIG_PATH), "signatures", SAMPLES[sample_id]["panel"] + ".csv")


# samples whose panel has a signature
TACIT_SAMPLE_IDS = [s for s in SAMPLE_IDS if os.path.exists(tacit_signature(s))]
if len(TACIT_SAMPLE_IDS) < len(SAMPLE_IDS):
    print(f"WARNING: TACIT skips {len(SAMPLE_IDS) - len(TACIT_SAMPLE_IDS)} samples whose panel has no signature in "
          f"{os.path.dirname(CONFIG_PATH)}/signatures/", file=sys.stderr)

# temporary to run on one sample
TACIT_SAMPLE_IDS=TACIT_SAMPLE_IDS

# per Xenium segmentation of XENIUM_CT_SEGS: samples imaged on Xenium whose run has it and whose panel has a signature
TACIT_XENIUM_SAMPLE_IDS = {seg: [s for s in XENIUM_CT_SAMPLE_IDS[seg] if s in TACIT_SAMPLE_IDS]
                           for seg in XENIUM_CT_SEGS}

# segmentation methods TACIT runs on (cell_type_annotation: tacit: seg_methods, default every method)
TACIT_SEG_METHODS = step_seg_methods(TACIT)

# cell type of every cell of one sample (cell_id, cell_type, TACIT's UMAP1/UMAP2)
rule tacit:
    input:
        script=script("_cell_type_annotation/run_tacit.R"),
        # from quantify_cells
        feature_table=results("segmentation/{seg_method}/{sample_id}/feature_table.csv"),
        signature=lambda wc: tacit_signature(wc.sample_id),
    output:
        cell_types=results("cell_type_annotation/tacit/{seg_method}/{sample_id}/cell_types.csv"),
        ctr=results("cell_type_annotation/tacit/{seg_method}/{sample_id}/ctr.csv"),
        thresholds=results("cell_type_annotation/tacit/{seg_method}/{sample_id}/thresholds.csv"),
        knn=results("cell_type_annotation/tacit/{seg_method}/{sample_id}/knn_fractions.csv"),
    params:
        cofactor=TACIT["cofactor"],
        r=TACIT["r"],
        p=TACIT["p"],
    threads: 2
    resources:
        runtime=240,
        mem='64G',
    log:
        results("cell_type_annotation/tacit/{seg_method}/{sample_id}/logs/tacit.log")
    container:
        config["containers"]["pixi"]
    shell:
        """
        {PX} -e tacit Rscript {input.script} \
        --feature_table {input.feature_table} \
        --signature {input.signature} \
        --cofactor {params.cofactor} \
        --r {params.r} \
        --p {params.p} \
        --threads {threads} \
        --out_csv {output.cell_types} \
        --out_ctr {output.ctr} \
        --out_thresholds {output.thresholds} \
        --out_knn {output.knn} \
        &> {log}
        """

# 10x protein intensities of the Xenium cells (read_xenium_sample) in the quantify_cells feature table format
rule xenium_protein_table:
    input:
        script=script("_cell_type_annotation/xenium_protein_table.py"),
    output:
        feature_table=results("cell_type_annotation/tacit/xenium_{ct_xenium_seg}/{sample_id}/feature_table.csv"),
    params:
        # ct_xenium_seg segmentation of the Xenium run (normalised_results/outs)
        xenium_dir=lambda wc: xenium_ct_seg_dir(wc.sample_id, wc.ct_xenium_seg),
    threads: 1
    resources:
        runtime=60,
        mem='32G',
    log:
        results("cell_type_annotation/tacit/xenium_{ct_xenium_seg}/{sample_id}/logs/xenium_protein_table.log")
    container:
        config["containers"]["pixi"]
    shell:
        """
        {PX} python -u {input.script} \
        --xenium_dir {params.xenium_dir} \
        --out_csv {output.feature_table} \
        &> {log}
        """

use rule tacit as tacit_xenium with:
    input:
        script=script("_cell_type_annotation/run_tacit.R"),
        # from xenium_protein_table
        feature_table=results("cell_type_annotation/tacit/xenium_{ct_xenium_seg}/{sample_id}/feature_table.csv"),
        signature=lambda wc: tacit_signature(wc.sample_id),
    output:
        cell_types=results("cell_type_annotation/tacit/xenium_{ct_xenium_seg}/{sample_id}/cell_types.csv"),
        ctr=results("cell_type_annotation/tacit/xenium_{ct_xenium_seg}/{sample_id}/ctr.csv"),
        thresholds=results("cell_type_annotation/tacit/xenium_{ct_xenium_seg}/{sample_id}/thresholds.csv"),
        knn=results("cell_type_annotation/tacit/xenium_{ct_xenium_seg}/{sample_id}/knn_fractions.csv"),
    params:
        cofactor=TACIT["xenium_cofactor"],
        r=TACIT["r"],
        p=TACIT["p"],
    log:
        results("cell_type_annotation/tacit/xenium_{ct_xenium_seg}/{sample_id}/logs/tacit.log")

# shell of the plot rules below (indented as in the rules, so the code of existing outputs is unchanged)
PLOT_TACIT_SHELL = """
        {PX} python -u {input.script} \
        --sample_ids {params.sample_ids:q} \
        --feature_tables {input.feature_tables} \
        --cell_types {input.cell_types} \
        --knn_fractions {input.knn_fractions} \
        --signatures {input.signatures} \
        --cofactor {params.cofactor} \
        --threads {threads} \
        --out_fractions {output.fractions} \
        --out_sample_fractions {output.sample_fractions} \
        &> {log}
        """

# cell type and mixed / unique summaries over all samples of a method; per sample, the same as bar plots and a
# mean intensity heatmap. Only the cell type fraction plots are declared, the other figures are written next to them
for _m in TACIT_SEG_METHODS:
    # the method's samples whose panel has a signature
    _samples = [s for s in seg_samples(_m) if s in TACIT_SAMPLE_IDS]
    _tacit_dir = results(f"cell_type_annotation/tacit/{_m}/")
    rule:
        name: f"plot_tacit_{_m}"
        input:
            script=script("_cell_type_annotation/plot_tacit.py"),
            # from quantify_cells
            feature_tables=expand(results(f"segmentation/{_m}/{{sample_id}}/feature_table.csv"), sample_id=_samples),
            cell_types=expand(_tacit_dir + "{sample_id}/cell_types.csv", sample_id=_samples),
            knn_fractions=expand(_tacit_dir + "{sample_id}/knn_fractions.csv", sample_id=_samples),
            signatures=[tacit_signature(s) for s in _samples],
        output:
            fractions=_tacit_dir + "summary/figures/cell_type_fractions.png",
            sample_fractions=expand(_tacit_dir + "{sample_id}/figures/cell_type_fractions.png", sample_id=_samples),
        params:
            sample_ids=_samples,
            cofactor=TACIT["cofactor"],
        threads: 1
        resources:
            runtime=120,
            mem='64G',
        log:
            _tacit_dir + "summary/logs/plot_tacit.log"
        container:
            config["containers"]["pixi"]
        shell:
            PLOT_TACIT_SHELL

# same plots for the 10x cells of each Xenium segmentation of XENIUM_CT_SEGS (10x protein intensities)
for _s in XENIUM_CT_SEGS:
    _samples = TACIT_XENIUM_SAMPLE_IDS[_s]
    _tacit_dir = results(f"cell_type_annotation/tacit/xenium_{_s}/")
    rule:
        name: f"plot_tacit_xenium_{_s}"
        input:
            script=script("_cell_type_annotation/plot_tacit.py"),
            # from xenium_protein_table
            feature_tables=expand(_tacit_dir + "{sample_id}/feature_table.csv", sample_id=_samples),
            cell_types=expand(_tacit_dir + "{sample_id}/cell_types.csv", sample_id=_samples),
            knn_fractions=expand(_tacit_dir + "{sample_id}/knn_fractions.csv", sample_id=_samples),
            signatures=[tacit_signature(s) for s in _samples],
        output:
            fractions=_tacit_dir + "summary/figures/cell_type_fractions.png",
            sample_fractions=expand(_tacit_dir + "{sample_id}/figures/cell_type_fractions.png", sample_id=_samples),
        params:
            sample_ids=_samples,
            cofactor=TACIT["xenium_cofactor"],
        threads: 1
        resources:
            runtime=120,
            mem='64G',
        log:
            _tacit_dir + "summary/logs/plot_tacit.log"
        container:
            config["containers"]["pixi"]
        shell:
            PLOT_TACIT_SHELL

# TACIT labels and plots of every method in TACIT_SEG_METHODS (on its own samples), and of the Xenium cells
# (samples imaged on Xenium)
rule tacit_all:
    input:
        seg_targets(results("cell_type_annotation/tacit/{seg_method}/{sample_id}/cell_types.csv"),
                    methods=TACIT_SEG_METHODS, sample_ids=TACIT_SAMPLE_IDS),
        expand(results("cell_type_annotation/tacit/{seg_method}/summary/figures/cell_type_fractions.png"),
               seg_method=TACIT_SEG_METHODS),
        xenium_ct_targets(results("cell_type_annotation/tacit/xenium_{ct_xenium_seg}/{sample_id}/cell_types.csv"),
                          sample_ids=TACIT_SAMPLE_IDS),
        # no plot for a segmentation without samples (plot_tacit.py needs at least one)
        [results(f"cell_type_annotation/tacit/xenium_{_s}/summary/figures/cell_type_fractions.png")
         for _s in XENIUM_CT_SEGS if TACIT_XENIUM_SAMPLE_IDS[_s]],
