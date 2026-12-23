# TACIT cell type annotation per segmentation method and signature, then plots over all samples (rules on
# {seg_method} and {signature}). {signature} is the name of a CSV in signatures/ next to
# the dataset config: {panel}.csv or {panel}_{name}.csv, every one of a sample's panel is run.
# Samples imaged on Xenium also get TACIT on 10x's own protein intensities (one xenium_{seg} folder per
# cell_type_annotation: xenium_segmentation entry)

# variables defined in other .smk files:
# os:                imported in Snakefile
# sys:               imported in Snakefile
# re:                imported in Snakefile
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


# signature CSVs: name -> path
TACIT_SIGNATURE_DIR = os.path.join(os.path.dirname(CONFIG_PATH), "signatures")
TACIT_SIGNATURES = {f[:-len(".csv")]: os.path.join(TACIT_SIGNATURE_DIR, f)
                    for f in sorted(os.listdir(TACIT_SIGNATURE_DIR)) if f.endswith(".csv")}


def tacit_signature_panel(signature):
    """Panel of a signature named {panel} or {panel}_{name}: the longest matching panel of experiments.yml (a panel
    name can start with another one), None without a match."""
    panels = {info["panel"] for info in SAMPLES.values()}
    return max((p for p in panels if signature == p or signature.startswith(p + "_")), key=len, default=None)


# per signature: samples of its panel (signatures without samples left out)
TACIT_SIGNATURE_SAMPLE_IDS = {sig: [s for s in SAMPLE_IDS if SAMPLES[s]["panel"] == tacit_signature_panel(sig)]
                              for sig in TACIT_SIGNATURES}
TACIT_SIGNATURE_SAMPLE_IDS = {sig: ids for sig, ids in TACIT_SIGNATURE_SAMPLE_IDS.items() if ids}

wildcard_constraints:
    signature="|".join(re.escape(sig) for sig in TACIT_SIGNATURES) or "(?!)",

# samples whose panel has a signature
TACIT_SAMPLE_IDS = [s for s in SAMPLE_IDS if any(s in ids for ids in TACIT_SIGNATURE_SAMPLE_IDS.values())]
if len(TACIT_SAMPLE_IDS) < len(SAMPLE_IDS):
    print(f"WARNING: TACIT skips {len(SAMPLE_IDS) - len(TACIT_SAMPLE_IDS)} samples whose panel has no signature in "
          f"{TACIT_SIGNATURE_DIR}/", file=sys.stderr)

# segmentation methods TACIT runs on (cell_type_annotation: tacit: seg_methods, default every method)
TACIT_SEG_METHODS = step_seg_methods(TACIT)

# cell type of every cell of one sample (cell_id, cell_type, TACIT's UMAP1/UMAP2)
rule tacit:
    input:
        script=script("_cell_type_annotation/run_tacit.R"),
        # from quantify_cells
        feature_table=results("segmentation/{seg_method}/{sample_id}/feature_table.csv"),
        signature=lambda wc: TACIT_SIGNATURES[wc.signature],
    output:
        cell_types=results("cell_type_annotation/tacit/{seg_method}/{sample_id}/{signature}/cell_types.csv"),
        ctr=results("cell_type_annotation/tacit/{seg_method}/{sample_id}/{signature}/ctr.csv"),
        thresholds=results("cell_type_annotation/tacit/{seg_method}/{sample_id}/{signature}/thresholds.csv"),
        knn=results("cell_type_annotation/tacit/{seg_method}/{sample_id}/{signature}/knn_fractions.csv"),
    params:
        cofactor=TACIT["cofactor"],
        r=TACIT["r"],
        p=TACIT["p"],
    threads: 2
    resources:
        runtime=240,
        mem='64G',
    log:
        results("cell_type_annotation/tacit/{seg_method}/{sample_id}/{signature}/logs/tacit.log")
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
        signature=lambda wc: TACIT_SIGNATURES[wc.signature],
    output:
        cell_types=results("cell_type_annotation/tacit/xenium_{ct_xenium_seg}/{sample_id}/{signature}/cell_types.csv"),
        ctr=results("cell_type_annotation/tacit/xenium_{ct_xenium_seg}/{sample_id}/{signature}/ctr.csv"),
        thresholds=results("cell_type_annotation/tacit/xenium_{ct_xenium_seg}/{sample_id}/{signature}/thresholds.csv"),
        knn=results("cell_type_annotation/tacit/xenium_{ct_xenium_seg}/{sample_id}/{signature}/knn_fractions.csv"),
    params:
        cofactor=TACIT["xenium_cofactor"],
        r=TACIT["r"],
        p=TACIT["p"],
    log:
        results("cell_type_annotation/tacit/xenium_{ct_xenium_seg}/{sample_id}/{signature}/logs/tacit.log")

# per tacit/ folder (segmentation method or xenium_{seg}): its samples
TACIT_FOLDER_SAMPLE_IDS = {m: seg_samples(m) for m in TACIT_SEG_METHODS}
TACIT_FOLDER_SAMPLE_IDS |= {f"xenium_{seg}": XENIUM_CT_SAMPLE_IDS[seg] for seg in XENIUM_CT_SEGS}


def tacit_plot_sample_ids(folder, signature):
    """Samples of a tacit/ folder with the signature's panel."""
    return [s for s in TACIT_FOLDER_SAMPLE_IDS[folder] if s in TACIT_SIGNATURE_SAMPLE_IDS[signature]]


def tacit_plot_samples(wildcards):
    """tacit_plot_sample_ids of a plot_tacit or plot_tacit_xenium job."""
    folder = wildcards.get("seg_method") or f"xenium_{wildcards.ct_xenium_seg}"
    return tacit_plot_sample_ids(folder, wildcards.signature)


def tacit_plot_files(pattern):
    """Input / params function: pattern for every sample of the plot, in tacit_plot_samples order."""
    return lambda wc: expand(pattern, sample_id=tacit_plot_samples(wc), **dict(wc.items()))


# cell type and mixed / unique summaries over all samples of a method; per sample, the same as bar plots and a
# mean intensity heatmap. Only the summary cell type fraction plot is declared, the other figures are written next to
# it and in the {sample_id}/{signature}/figures/ folders (an output cannot list samples that depend on a wildcard)
rule plot_tacit:
    input:
        script=script("_cell_type_annotation/plot_tacit.py"),
        # from quantify_cells
        feature_tables=tacit_plot_files(results("segmentation/{seg_method}/{sample_id}/feature_table.csv")),
        # from tacit
        cell_types=tacit_plot_files(results("cell_type_annotation/tacit/{seg_method}/{sample_id}/{signature}/cell_types.csv")),
        knn_fractions=tacit_plot_files(results("cell_type_annotation/tacit/{seg_method}/{sample_id}/{signature}/knn_fractions.csv")),
        signatures=lambda wc: [TACIT_SIGNATURES[wc.signature]] * len(tacit_plot_samples(wc)),
    output:
        fractions=results("cell_type_annotation/tacit/{seg_method}/summary/{signature}/figures/cell_type_fractions.png"),
    params:
        sample_ids=tacit_plot_samples,
        sample_fractions=tacit_plot_files(results("cell_type_annotation/tacit/{seg_method}/{sample_id}/{signature}/figures/cell_type_fractions.png")),
        cofactor=TACIT["cofactor"],
    threads: 1
    resources:
        runtime=120,
        mem='64G',
    log:
        results("cell_type_annotation/tacit/{seg_method}/summary/{signature}/logs/plot_tacit.log")
    container:
        config["containers"]["pixi"]
    shell:
        """
        {PX} python -u {input.script} \
        --sample_ids {params.sample_ids:q} \
        --feature_tables {input.feature_tables} \
        --cell_types {input.cell_types} \
        --knn_fractions {input.knn_fractions} \
        --signatures {input.signatures} \
        --cofactor {params.cofactor} \
        --threads {threads} \
        --out_fractions {output.fractions} \
        --out_sample_fractions {params.sample_fractions} \
        &> {log}
        """

# same plots for the 10x cells of each Xenium segmentation of XENIUM_CT_SEGS (10x protein intensities)
use rule plot_tacit as plot_tacit_xenium with:
    input:
        script=script("_cell_type_annotation/plot_tacit.py"),
        # from xenium_protein_table
        feature_tables=tacit_plot_files(results("cell_type_annotation/tacit/xenium_{ct_xenium_seg}/{sample_id}/feature_table.csv")),
        # from tacit_xenium
        cell_types=tacit_plot_files(results("cell_type_annotation/tacit/xenium_{ct_xenium_seg}/{sample_id}/{signature}/cell_types.csv")),
        knn_fractions=tacit_plot_files(results("cell_type_annotation/tacit/xenium_{ct_xenium_seg}/{sample_id}/{signature}/knn_fractions.csv")),
        signatures=lambda wc: [TACIT_SIGNATURES[wc.signature]] * len(tacit_plot_samples(wc)),
    output:
        fractions=results("cell_type_annotation/tacit/xenium_{ct_xenium_seg}/summary/{signature}/figures/cell_type_fractions.png"),
    params:
        sample_ids=tacit_plot_samples,
        sample_fractions=tacit_plot_files(results("cell_type_annotation/tacit/xenium_{ct_xenium_seg}/{sample_id}/{signature}/figures/cell_type_fractions.png")),
        cofactor=TACIT["xenium_cofactor"],
    log:
        results("cell_type_annotation/tacit/xenium_{ct_xenium_seg}/summary/{signature}/logs/plot_tacit.log")

# TACIT labels and plots of every signature, for every method in TACIT_SEG_METHODS (on its own samples) and for the
# Xenium cells (samples imaged on Xenium)
rule tacit_all:
    input:
        [seg_targets(results("cell_type_annotation/tacit/{seg_method}/{sample_id}/{signature}/cell_types.csv"),
                     methods=TACIT_SEG_METHODS, sample_ids=ids, signature=sig)
         for sig, ids in TACIT_SIGNATURE_SAMPLE_IDS.items()],
        [xenium_ct_targets(results("cell_type_annotation/tacit/xenium_{ct_xenium_seg}/{sample_id}/{signature}/cell_types.csv"),
                           sample_ids=ids, signature=sig)
         for sig, ids in TACIT_SIGNATURE_SAMPLE_IDS.items()],
        # no plot without samples: plot_tacit.py needs at least one
        [results(f"cell_type_annotation/tacit/{folder}/summary/{sig}/figures/cell_type_fractions.png")
         for folder in TACIT_FOLDER_SAMPLE_IDS for sig in TACIT_SIGNATURE_SAMPLE_IDS if tacit_plot_sample_ids(folder, sig)],
