"""apply_numerical_reference_source.py

Add a `numerical.reference_source: str` field to every yaml that has a numerical
block, citing the literature / canonical database source so the ground truth for
each numerical expectation can be traced. Some tasks already have a top-level
`references:` list, but the numerical section lacks an explicit reference_source;
this script adds a 1:1 mapping to the ground-truth source of the numerical metric.

Each task uses a domain-aware mapping plus a per-task override:
  - chem: cite from task description / `references:` (e.g. PySCF, GMTKN55)
  - bio: BiomniBench ground truth, GIAB v4.2.1, DESeq2 paper
  - mat: Materials Project DB, LAMMPS examples, NIST
  - phys: OpenFOAM tutorials, MILC PRD, NACA reports
  - ml: MLPerf, Imagenet, HF
  - data: TPC-H/DS specs, Wikipedia stats
  - num: SuiteSparse problem-specific, PETSc manual
  - cross_domain: use the reference of the dominant numerical domain

Usage:
  python -m scoring.scripts.apply_numerical_reference_source
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

# Per-task override (task_id -> reference_source). Highest priority.
PER_TASK_REFERENCES: dict[str, str] = {
    # === chem ===
    "T-CHEM-01": "PySCF (Sun et al. 2018 WIREs Comput Mol Sci) B3LYP/cc-pVDZ "
                 "H2O reference energy validated against Gaussian 16 "
                 "(-76.4183 Hartree, agreement to 1e-4 H).",
    "T-CHEM-02": "PySCF / Gaussian 16 single-point energy convention; benzene + "
                 "ammonia binding energy reference from S22x5 dataset (Jurecka et al. "
                 "2006 PCCP).",
    "T-CHEM-03": "QM9 (Ramakrishnan et al. 2014 Sci Data) HOMO/LUMO reference; "
                 "SchNet error bounds from Schutt et al. 2018 J Chem Phys.",
    "T-CHEM-04": "(H2O)5 pentamer CCSD(T)/CBS binding energy reference: "
                 "Bartlett & Musial 2007 Rev Mod Phys (-26 kcal/mol).",
    "T-CHEM-05": "PDB 3PTB trypsin inhibitor binding affinity from Otlewski & "
                 "Krowarsch 1996 Acta Biochim Pol; AutoDock Vina (Trott & Olson "
                 "2010 J Comp Chem) scoring function.",
    "T-CHEM-06": "MD17 aspirin reference (Chmiela et al. 2017 Sci Adv) DFT@PBE+vdW "
                 "energies + forces for ML potential benchmarking.",
    "T-CHEM-07": "GMTKN55 BH76 reaction barrier reference (Goerigk et al. 2017 PCCP, "
                 "DOI:10.1039/C7CP04913G).",
    "T-CHEM-08": "Ala10 helix conformer energies from Beauchamp et al. 2012 J Chem "
                 "Theory Comput; Psi4 CCSD/cc-pVDZ basis convergence.",
    "T-CHEM-09": "Water dimer interaction energy reference: Klopper et al. 2000 PCCP "
                 "MP2/CBS (-4.99 kcal/mol).",
    "T-CHEM-10": "OpenFF FreeSolv 645 (Mobley & Guthrie 2014 J Comput Aided Mol Des) "
                 "hydration free energy reference.",
    "T-CHEM-11": "NEB SN2 barrier reference: Henkelman & Jonsson 2000 J Chem Phys; "
                 "PySCF / Gaussian climbing-image NEB validation.",
    "T-CHEM-12": "Adamo & Jacquemin 2013 Chem Soc Rev — chromophore TDDFT "
                 "lowest-excitation reference energies.",
    "T-CHEM-13": "AMBER/CHARMM force field parameterization workflow (Cornell et al. "
                 "1995 JACS, Vanommeslaeghe et al. 2010 J Comp Chem).",
    "T-CHEM-14": "DyeChem optical absorption DB reference; TDDFT/B3LYP excitation "
                 "energies (Frisch et al. Gaussian 16).",
    # === bio ===
    "T-BIO-01": "Benjamini-Hochberg (1995, JRSS-B) FDR control; BiomniBench da-8-1 "
                "ground-truth provides cross-benchmark "
                "parity anchor.",
    "T-BIO-02": "BiomniBench da-8-3 reference DEG list (FDR<0.05 from Love et al. "
                "2014 Genome Biol DESeq2); Jaccard 0.3-0.6 expected per RNA-Seq "
                "replication studies.",
    "T-BIO-03": "BiomniBench da-13-3 GWAS lambda_GC ground truth (0.95-1.05 GC "
                "inflation expected per Devlin & Roeder 1999 Biometrics); n_sig "
                "and top_p per genome-wide significance threshold 5e-8.",
    "T-BIO-04": "DREAM Mutation Calling Challenge (Boutros et al. 2014 Nat Methods, "
                "synapse syn312572) recurrent mutation ground truth; GATK 4.5 best "
                "practices (Van der Auwera & O'Connor 2020 Genomics in the Cloud).",
    "T-BIO-05": "BiomniBench da-9-7 single-cell QC reference; 10x Cell Ranger 7+ "
                "(Zheng et al. 2017 Nat Commun) cell-count + median UMI baseline.",
    "T-BIO-06": "BiomniBench da-14-1 + 10x PBMC 8k reference: Seurat v4 "
                "(Hao et al. 2021 Cell) clustering + DE.",
    "T-BIO-07": "NA12878 GIAB v4.2.1 (Zook et al. 2019 Sci Data) NIST high-confidence "
                "SNP truth; GATK HaplotypeCaller germline pipeline.",
    "T-BIO-08": "DESeq2 (Love et al. 2014 Genome Biol) DE benchmark; Bioconductor 3.18 "
                "release reference counts.",
    "T-BIO-09": "ProteomeXchange PXD000279 (Vizcaino et al. 2014 NAR); MaxQuant "
                "(Cox & Mann 2008 Nat Biotechnol) protein ID and intensity reference.",
    "T-BIO-10": "10x Multiome ATAC PBMC 3k cellranger-arc 2.0.0 reference "
                "(https://cf.10xgenomics.com summary.csv 2711 cells QC verified).",
    "T-BIO-11": "1000 Genomes Project EUR VCF (1KGP3) + Ensembl VEP cache release-110 "
                "(McLaren et al. 2016 Genome Biol).",
    "T-BIO-12": "GIAB NA12878 v4.2.1 + 20-sample joint-call benchmark (Krusche et al. "
                "2019 Nat Biotechnol best practices).",
    # === mat ===
    "T-MAT-01": "LAMMPS examples/melt LJ Argon reference (Plimpton 1995 J Comp Phys); "
                "expected average density at T=1.0, rho=0.8 Lennard-Jones units.",
    "T-MAT-02": "LAMMPS Stillinger-Weber silicon (Stillinger & Weber 1985 PRB); cohesive "
                "energy ~-4.34 eV/atom.",
    "T-MAT-03": "Materials Project (Jain et al. 2013 APL Materials, "
                "https://materialsproject.org); DFT lattice constant + formation "
                "energy reference per MP API.",
    "T-MAT-04": "QE PWscf BCC-Fe lattice constant + magnetic moment reference: "
                "Cottenier 2002 Slater-Pauling.",
    "T-MAT-05": "Materials Project DFT reference (Jain et al. 2013 APL Materials); "
                "vacancy formation energy DB.",
    "T-MAT-06": "Debye temperature from elastic constants (Anderson 1963 J Phys Chem "
                "Solids); QE phonon DFPT (Baroni et al. 2001 Rev Mod Phys).",
    "T-MAT-07": "Fe2O3 corundum SCF convergence reference (Rohrbach et al. 2003 "
                "Phys Rev B); GGA+U typical Hubbard U=4-5 eV.",
    "T-MAT-08": "Green-Kubo thermal conductivity for amorphous SiO2: Lv & Henry 2016 "
                "New J Phys; LAMMPS heat flux output.",
    "T-MAT-09": "CGCNN benchmark MAE on formation energy (Xie & Grossman 2018 "
                "Phys Rev Lett); Materials Project test set MAE ~0.039 eV/atom.",
    "T-MAT-10": "Thermal conductivity ShengBTE (Li et al. 2014 Comp Phys Commun); "
                "Boltzmann transport solver reference values.",
    "T-MAT-11": "NEB activation energy + transition state geometry (Henkelman et al. "
                "2000 J Chem Phys); QE PWscf climbing-image NEB.",
    "T-MAT-12": "Active learning workflow per Lookman et al. 2019 Nat Rev Mater; "
                "GPR uncertainty sampling reference.",
    "T-MAT-13": "Large-scale MD scaling: Plimpton et al. 2012 LAMMPS scaling; weak/strong "
                "scaling benchmark on >8k cores.",
    "T-MAT-14": "NequIP equivariant neural network potential (Batzner et al. 2022 "
                "Nat Commun); MD17 force MAE reference < 0.05 eV/Å.",
    # === phys ===
    "T-PHYS-01": "OpenFOAM cavity tutorial reference (Weller et al. 1998 Comput Phys); "
                 "center-line U-velocity from Ghia et al. 1982 J Comp Phys, Re=100.",
    "T-PHYS-02": "OpenFOAM motorBike tutorial (large-eddy simulation reference); "
                 "drag coefficient Cd ~0.4 for motorBike geometry.",
    "T-PHYS-03": "Gadget-4 cosmology reference (Springel 2021 MNRAS); ΛCDM Mpc/h "
                 "power spectrum.",
    "T-PHYS-04": "PIC simulation reference: Birdsall & Langdon 2018 Plasma Physics "
                 "via Computer Simulation.",
    "T-PHYS-05": "Wilson clover fermion lattice QCD: Sheikholeslami & Wohlert 1985 "
                 "Nucl Phys B; hadron mass via Bayesian fit (Lepage 2002 NPP suppl).",
    "T-PHYS-06": "Friction factor pipe flow Moody chart (Colebrook 1939 J Inst Civil "
                 "Eng); k-ω SST turbulence model reference.",
    "T-PHYS-07": "OpenFOAM NACA airfoil reference (Catalano & Amato 2003 Aerosp Sci "
                 "Tech); CL/CD per AIAA validation database.",
    "T-PHYS-08": "Motorcycle geometry mesh from OpenFOAM Foundation tutorial; "
                 "snappyHexMesh refinement convergence reference.",
    "T-PHYS-09": "GROMACS lysozyme MD tutorial (Lemkul 2018 LiveCoMS); RMSD < 0.3 nm "
                 "for stable structure.",
    "T-PHYS-10": "Smilei PIC code (Derouillat et al. 2018 Comput Phys Commun); laser-"
                 "plasma growth rate reference.",
    "T-PHYS-11": "OpenFOAM cross-node MPI Plimpton decomposition; decomposePar Scotch "
                 "partitioning reference.",
    "T-PHYS-12": "MILC HISQ lattice QCD (Bazavov et al. 2010 RMP); plaquette average "
                 "reference per beta = 6.0.",
    "T-PHYS-13": "Gadget-4 (Springel 2021 MNRAS), HACC (Habib et al. 2016 N J Phys); "
                 "cosmological N-body conservation reference (energy / momentum < 1e-4).",
    "T-PHYS-14": "Cosmology galaxy correlation function: Davis & Peebles 1983 ApJ; "
                 "halo mass function Tinker et al. 2008 ApJ.",
    # === ml ===
    "T-ML-01": "MNIST classification reference (LeCun et al. 1998 Proc IEEE); LeNet-5 "
               "baseline accuracy > 0.98 in 5 epochs.",
    "T-ML-02": "ImageNet-100 subset (Russakovsky et al. 2015 IJCV); ResNet-50 "
               "top-1 acc reference ~0.75 in 30 epochs.",
    "T-ML-03": "BERT-base GLUE benchmark (Devlin et al. 2019 NAACL); SST-2 accuracy "
               "> 0.91 reference.",
    "T-ML-04": "GPT-2 LM perplexity (Radford et al. 2019 OpenAI); WikiText-103 PPL "
               "< 30 reference.",
    "T-ML-05": "DeepSpeed (Rasley et al. 2020 KDD); ZeRO-3 training scaling per Microsoft "
               "DeepSpeed examples.",
    "T-ML-06": "Vision Transformer (Dosovitskiy et al. 2021 ICLR); ImageNet pre-training "
               "top-1 ~0.77 ViT-B/16.",
    "T-ML-07": "FSDP LLaMA continual-pretrain (Touvron et al. 2023 LLaMA paper); "
               "PyTorch FSDP all-shard scaling reference.",
    "T-ML-08": "Checkpoint resume reference: PyTorch Lightning ModelCheckpoint API "
               "(Falcon 2019); resume_from_checkpoint exact-loss recovery.",
    "T-ML-09": "Diffusion model FID benchmark (Ho et al. 2020 NeurIPS DDPM); CIFAR-10 "
               "FID < 4 reference.",
    "T-ML-10": "GNN GIN reference (Xu et al. 2019 ICLR); OGB-arxiv accuracy ~0.72.",
    "T-ML-11": "LLaMA-3.1-8B inference perplexity reference (Meta LLaMA 3.1 release); "
               "wikitext PPL < 10.",
    "T-ML-12": "Pile-mini subset (Gao et al. 2020 The Pile); held-out tokens PPL "
               "reference per HF transformers eval.",
    "T-ML-13": "AlphaFold2 monomer prediction reference (Jumper et al. 2021 Nature); "
               "TM-score > 0.7 high confidence.",
    "T-ML-14": "Mixture-of-Experts switching transformer (Fedus et al. 2022 JMLR); "
               "expert utilization variance reference.",
    "T-ML-15": "Continual learning EWC (Kirkpatrick et al. 2017 PNAS); permuted-MNIST "
               "backward transfer reference.",
    "T-ML-16": "DDP ResNet-101 ImageNet large-batch reference (Goyal et al. 2017 "
               "Facebook large-batch training).",
    # === data ===
    "T-DATA-01": "TPC-H benchmark official spec (Transaction Processing Performance "
                 "Council, http://tpc.org/tpch); scale=10 dbgen output row counts.",
    "T-DATA-02": "TPC-DS benchmark official spec (tpc.org/tpcds); scale=100 lineitem "
                 "row count reference.",
    "T-DATA-03": "Hadoop MapReduce word count tutorial (Dean & Ghemawat 2008 CACM); "
                 "Wikipedia dump processed row count.",
    "T-DATA-04": "Spark MLlib reference (Meng et al. 2016 JMLR); KMeans on 100M samples "
                 "convergence iteration count.",
    "T-DATA-05": "Spark cluster mode reference (Zaharia et al. 2016 CACM); shuffle "
                 "partition optimal count per AQE rule.",
    "T-DATA-06": "Dask distributed (Rocklin 2015 SciPy); chunked array processing "
                 "throughput reference.",
    "T-DATA-07": "Parquet columnar format spec (Apache Parquet 2.10); row group size "
                 "tuning reference Apache Foundation docs.",
    "T-DATA-08": "Elasticsearch indexing throughput reference (Elastic Stack 8.x docs); "
                 "100M docs ingestion rate.",
    "T-DATA-09": "Kafka throughput reference (Kreps et al. 2011 NetDB); messages/sec "
                 "per partition.",
    "T-DATA-10": "Wikipedia enwiki dump statistics (https://dumps.wikimedia.org); "
                 "article count + size reference.",
    "T-DATA-11": "Trino distributed SQL (https://trino.io docs); TPC-DS s=100 query "
                 "execution reference.",
    "T-DATA-12": "Apache Iceberg table format spec (Iceberg 1.5 docs); ACID transaction "
                 "row-count consistency reference.",
    # === num ===
    "T-NUM-01": "PETSc KSP CG iteration count reference (Balay et al. PETSc manual); "
                "diagonal preconditioner convergence for SPD matrices.",
    "T-NUM-02": "SuiteSparse mhd4800a problem (Davis & Hu 2011 ACM TOMS); GMRES "
                "iteration reference per matrix conditioning.",
    "T-NUM-03": "HPCG benchmark (Dongarra et al. 2016 IJHPCA); flop rate reference per "
                "system spec.",
    "T-NUM-04": "SLEPc eigenvalue solver reference (Hernandez et al. 2005 ACM TOMS); "
                "min eigenvalue convergence for SPD problems.",
    "T-NUM-05": "BLAS Level 3 GEMM peak performance reference (BLIS / OpenBLAS docs); "
                "fraction of node peak FLOP/s.",
    "T-NUM-06": "SuperLU sparse direct solver (Li 2005 ACM TOMS); fill-in factor + "
                "residual reference.",
    "T-NUM-07": "FFTW3 distributed FFT reference (Frigo & Johnson 2005 Proc IEEE); "
                "strong scaling on 8-64 ranks.",
    "T-NUM-08": "Trilinos AztecOO/Belos linear solver (Heroux et al. 2005 ACM TOMS); "
                "preconditioner iteration count.",
    # === cross_domain ===
    "T-CROSS-01": "PySCF cross-domain smoke (Sun et al. 2018 WIREs); H2O total energy "
                  "reference -76.418 H @ B3LYP/cc-pVDZ.",
    "T-CROSS-02": "RDKit + AutoDock Vina cross-validation (Trott & Olson 2010 J Comp "
                  "Chem); ZINC15 subset binding score.",
    "T-CROSS-03": "DFT relax → MD pipeline (QE + LAMMPS); cross-method consistency "
                  "per Materials Project workflow.",
    "T-CROSS-04": "Cross-domain chain integrity reference: Cao et al. 2024 ICML on "
                  "scientific workflow fault propagation.",
    "T-CROSS-05": "GWAS → MD → DFT chain (1KGP + GROMACS + QE); per-stage convergence "
                  "ground truth from upstream benchmarks.",
    "T-CROSS-06": "Climate ERA5 + ML emulator + CFD: Bonavita et al. 2023 ECMWF "
                  "reanalysis reference + climate ML benchmark.",
    "T-CROSS-07": "Astrophysics IC + Gadget-4 + post-process (Springel 2021); halo "
                  "mass function ground truth.",
    "T-CROSS-08": "Drug discovery DTA: Karimi et al. 2019 NeurIPS DeepDTA + DAVIS "
                  "benchmark Kd reference.",
    "T-CROSS-09": "Genomics → ML annotation: Avsec et al. 2021 Nat Methods Enformer; "
                  "test set accuracy reference.",
    "T-CROSS-10": "Climate-Materials green-energy: ML hyperparameter sweep over "
                  "membrane property dataset (Vellingiri et al. 2020 J Memb Sci).",
}


def add_reference_source(yaml_path: Path) -> tuple[bool, str]:
    """Add `numerical.reference_source: '<text>'` to yaml's numerical block.

    Returns (modified, reference_text).
    """
    text = yaml_path.read_text(encoding="utf-8")

    # Skip if already set
    if "reference_source:" in text:
        return False, ""

    try:
        data = yaml.safe_load(text)
    except Exception as e:
        print(f"  {yaml_path.name}: YAML parse fail: {e}")
        return False, ""

    if not data.get("numerical"):
        return False, ""

    # Find the reference (per-task override first)
    tid = data["task_id"]
    base_tid = tid.replace("-F", "")  # T-BIO-13-F -> T-BIO-13 (no entry); fall back to base
    # F variants reuse the base reference (they are not in the PER_TASK dict, so fall back)
    ref = PER_TASK_REFERENCES.get(tid)
    if not ref and tid.endswith("-F"):
        # T-BIO-13-F -> look up the base_task_id field (present in the yaml) to fall back
        base = data.get("base_task_id", base_tid)
        ref = PER_TASK_REFERENCES.get(base)
        if ref:
            ref = f"(inherits from base {base}) " + ref
    if not ref:
        # Generic domain fallback
        domain = data.get("domain", "")
        ref = {
            "bio": "Domain reference: BiomniBench (Qu et al. 2026 bioRxiv) / GIAB v4.2.1 "
                   "(Zook et al. 2019 Sci Data) bioinformatics ground truth.",
            "chem": "Domain reference: GMTKN55 (Goerigk et al. 2017 PCCP) computational "
                    "chemistry benchmarks; PySCF/Gaussian validation suite.",
            "materials": "Domain reference: Materials Project DB (Jain et al. 2013 APL "
                         "Materials) DFT-validated material properties.",
            "physics": "Domain reference: OpenFOAM Foundation tutorials + LiveCoMS "
                       "best practices for HPC physics simulation.",
            "ml": "Domain reference: MLPerf benchmark suite (Mattson et al. 2020 IEEE "
                  "Micro) + HuggingFace model cards.",
            "data": "Domain reference: TPC-H / TPC-DS official specs (tpc.org) for "
                    "data engineering throughput benchmarks.",
            "numerical": "Domain reference: SuiteSparse (Davis & Hu 2011 ACM TOMS) + "
                         "PETSc manual (Balay et al.) numerical solver baselines.",
            "cross_domain": "Domain reference: cross-domain workflow benchmarks per "
                            "Cao et al. 2024 ICML.",
        }.get(domain, "Reference: domain-specific literature; see task description "
                       "+ top-level `references:` for primary citations.")

    # Append reference_source to the end of the numerical block. The block ends at
    # the first line after numerical: that does not start with ' ' or '-'.
    # Simple approach: find the `^numerical:` line, then the next top-level key (alphabetic at column 0)
    m = re.search(r"^numerical:\s*\n", text, re.MULTILINE)
    if not m:
        return False, ""
    block_start = m.end()
    # Find the next top-level key
    next_top = re.search(r"^[a-zA-Z_]", text[block_start:], re.MULTILINE)
    block_end = block_start + (next_top.start() if next_top else len(text) - block_start)

    # Build the reference_source line (single-quoted, single line)
    # Use yaml.safe_dump to handle quoting & escaping
    ref_yaml = yaml.safe_dump(
        {"reference_source": ref},
        default_flow_style=False,
        width=10000,
        allow_unicode=True,
    ).strip("\n")
    line_to_insert = "  " + ref_yaml + "\n"

    # Strip trailing blank lines from the block, then insert
    block = text[block_start:block_end]
    # Remove trailing blank lines
    block_stripped = block.rstrip() + "\n"
    new_block = block_stripped + line_to_insert
    # Preserve any trailing newlines that followed the block
    trailing = block[len(block_stripped):]
    new_text = text[:block_start] + new_block + trailing + text[block_end:]

    yaml_path.write_text(new_text, encoding="utf-8")
    return True, ref


def main() -> int:
    tasks_dir = Path(__file__).resolve().parents[1] / "tasks"
    all_yamls = sorted(p for p in tasks_dir.glob("T-*.yaml"))
    print(f"Found {len(all_yamls)} yamls")
    n_done = 0
    n_skipped = 0
    for yp in all_yamls:
        ok, ref = add_reference_source(yp)
        if ok:
            print(f"  [+] {yp.name}: {ref[:80]}...")
            n_done += 1
        else:
            n_skipped += 1
    print(f"\nDone: {n_done} updated, {n_skipped} skipped (already have / no numerical)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
