"""
scripts/package_submission.py
Packages the complete CSE471 submission into structured ZIP files:
1. 12412593_FireGuard_SourceCode.zip (and 21_FireGuard_SourceCode.zip)
2. 12412593_FireGuard_Complete_Submission.zip (and 21_FireGuard_Complete_Submission.zip)
Excludes .venv, .git, raw datasets, runs, and temporary files.
"""

import os
import zipfile
import json
from pathlib import Path

WORKSPACE_DIR = Path(__file__).resolve().parent.parent

def create_source_code_zip(zip_path: Path):
    print(f"Creating Source Code archive: {zip_path.name}...")
    
    # Load manifest filenames to include only the 16 curated benchmark images/labels
    manifest_path = WORKSPACE_DIR / "dataset" / "benchmark_manifest.json"
    benchmark_filenames = set()
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest_data = json.load(f)
            benchmark_filenames = {item["filename"] for item in manifest_data}

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        # 1. Root files
        root_files = [
            "app.py",
            "requirements.txt",
            "README.md",
            "Dockerfile",
            "packages.txt",
            "render.yaml",
            ".dockerignore",
            ".gitignore"
        ]
        for rf in root_files:
            p = WORKSPACE_DIR / rf
            if p.exists():
                zf.write(p, arcname=rf)

        # 2. src directory (skip __pycache__)
        src_dir = WORKSPACE_DIR / "src"
        for p in src_dir.rglob("*.py"):
            if "__pycache__" not in p.parts:
                arcname = p.relative_to(WORKSPACE_DIR)
                zf.write(p, arcname=str(arcname))

        # 3. scripts directory (skip __pycache__)
        scripts_dir = WORKSPACE_DIR / "scripts"
        for p in scripts_dir.rglob("*.py"):
            if "__pycache__" not in p.parts:
                arcname = p.relative_to(WORKSPACE_DIR)
                zf.write(p, arcname=str(arcname))

        # 4. models/best.pt
        best_pt = WORKSPACE_DIR / "models" / "best.pt"
        if best_pt.exists():
            zf.write(best_pt, arcname="models/best.pt")

        # 5. assets
        assets_dir = WORKSPACE_DIR / "assets"
        if assets_dir.exists():
            for p in assets_dir.rglob("*"):
                if p.is_file():
                    arcname = p.relative_to(WORKSPACE_DIR)
                    zf.write(p, arcname=str(arcname))

        # 6. results/metrics.json
        res_p = WORKSPACE_DIR / "results" / "metrics.json"
        if res_p.exists():
            zf.write(res_p, arcname="results/metrics.json")

        # 7. submission_assets (excluding heavy temp docx images)
        sub_dir = WORKSPACE_DIR / "submission_assets"
        if sub_dir.exists():
            for p in sub_dir.glob("*.*"):
                if p.is_file() and not p.name.startswith("temp_"):
                    arcname = p.relative_to(WORKSPACE_DIR)
                    zf.write(p, arcname=str(arcname))

        # 8. dataset benchmark set (data.yaml, benchmark_manifest.json, and the 16 test images/labels)
        if manifest_path.exists():
            zf.write(manifest_path, arcname="dataset/benchmark_manifest.json")
        data_yaml = WORKSPACE_DIR / "dataset" / "data.yaml"
        if data_yaml.exists():
            zf.write(data_yaml, arcname="dataset/data.yaml")

        test_img_dir = WORKSPACE_DIR / "dataset" / "images" / "test"
        test_lbl_dir = WORKSPACE_DIR / "dataset" / "labels" / "test"
        if test_img_dir.exists():
            for img_name in benchmark_filenames:
                p_img = test_img_dir / img_name
                if p_img.exists():
                    zf.write(p_img, arcname=f"dataset/images/test/{img_name}")
                stem = Path(img_name).stem
                p_lbl = test_lbl_dir / f"{stem}.txt"
                if p_lbl.exists():
                    zf.write(p_lbl, arcname=f"dataset/labels/test/{stem}.txt")

    size_mb = os.path.getsize(zip_path) / (1024 * 1024)
    print(f"Done: {zip_path.name} ({size_mb:.2f} MB)")

def create_complete_submission_zip(zip_path: Path):
    print(f"Creating Complete Submission archive: {zip_path.name}...")
    source_zip = WORKSPACE_DIR / "12412593_FireGuard_SourceCode.zip"
    
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        # Add PDF Report
        pdf_p = WORKSPACE_DIR / "12412593_FireGuard_Report.pdf"
        if pdf_p.exists():
            zf.write(pdf_p, arcname="12412593_FireGuard_Report.pdf")

        # Add DOCX Report
        docx_p = WORKSPACE_DIR / "12412593_FireGuard_Report.docx"
        if docx_p.exists():
            zf.write(docx_p, arcname="12412593_FireGuard_Report.docx")

        # Add PPTX Presentation
        pptx_p = WORKSPACE_DIR / "12412593_FireGuard_PPT.pptx"
        if pptx_p.exists():
            zf.write(pptx_p, arcname="12412593_FireGuard_PPT.pptx")

        # Add Source Code Zip inside or expand source files
        if source_zip.exists():
            zf.write(source_zip, arcname="12412593_FireGuard_SourceCode.zip")

        # Also add README.md
        readme_p = WORKSPACE_DIR / "README.md"
        if readme_p.exists():
            zf.write(readme_p, arcname="README.md")

    size_mb = os.path.getsize(zip_path) / (1024 * 1024)
    print(f"Done: {zip_path.name} ({size_mb:.2f} MB)")

if __name__ == "__main__":
    src_zip_reg = WORKSPACE_DIR / "12412593_FireGuard_SourceCode.zip"
    src_zip_roll = WORKSPACE_DIR / "21_FireGuard_SourceCode.zip"
    comp_zip_reg = WORKSPACE_DIR / "12412593_FireGuard_Complete_Submission.zip"
    comp_zip_roll = WORKSPACE_DIR / "21_FireGuard_Complete_Submission.zip"

    create_source_code_zip(src_zip_reg)
    import shutil
    shutil.copy2(src_zip_reg, src_zip_roll)
    print(f"Copied alias to: {src_zip_roll.name}")

    create_complete_submission_zip(comp_zip_reg)
    shutil.copy2(comp_zip_reg, comp_zip_roll)
    print(f"Copied alias to: {comp_zip_roll.name}")
