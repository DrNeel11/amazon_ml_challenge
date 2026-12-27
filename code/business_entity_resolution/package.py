"""Build <team>_submission.zip in the structure required by the challenge.

  python package.py [out_dir]

Takes output/ (the two TSVs), code/business_entity_resolution/{src, README.md,
requirements.txt, run_all.sh} and Documentation_template.md from the
repository root. Caches and machine-specific launch scripts are left out.
"""
import os
import sys
import zipfile

TEAM = "xverta"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def main(out_dir):
    path = os.path.join(out_dir, f"{TEAM}_submission.zip")
    files = [("output/matching_results.tsv", "output/matching_results.tsv"),
             ("output/candidate_pairs.tsv", "output/candidate_pairs.tsv"),
             ("Documentation_template.md", "Documentation_template.md")]
    base = "code/business_entity_resolution"
    for name in ("README.md", "requirements.txt", "run_all.sh"):
        files.append((f"{base}/{name}", f"{base}/{name}"))
    for f in sorted(os.listdir(os.path.join(HERE, "src"))):
        if f.endswith(".py"):
            files.append((f"{base}/src/{f}", f"{base}/src/{f}"))
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for src, arc in files:
            z.write(os.path.join(ROOT, src), arc)
    print(f"wrote {path}: {len(files)} files, {os.path.getsize(path) / 1e6:.0f} MB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "D:/ml_amazon_work")
