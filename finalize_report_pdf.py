"""Embed missing Adobe-GB1 Unicode mappings without changing report layout or fonts."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, NameObject


def finalize_report(path: Path):
    reader = PdfReader(path)
    writer = PdfWriter(clone_from=reader)
    fonts = {}
    for page in writer.pages:
        for reference in page.get("/Resources", {}).get("/Font", {}).values():
            font = reference.get_object()
            descendants = font.get("/DescendantFonts", [])
            if not descendants or "/ToUnicode" in font:
                continue
            system = descendants[0].get_object().get("/CIDSystemInfo", {})
            if system.get("/Registry") == "Adobe" and system.get("/Ordering") == "GB1":
                fonts[reference.idnum] = font
    if fonts:
        result = subprocess.run(["kpsewhich", "--format=cmap", "Adobe-GB1-UCS2"],
                                capture_output=True, encoding="utf-8", errors="replace")
        cmap = Path(result.stdout.strip())
        if result.returncode or not cmap.is_file():
            raise RuntimeError("Missing Adobe-GB1-UCS2: install MiKTeX adobemapping (mpm --install=adobemapping)")
        stream = DecodedStreamObject()
        stream.set_data(cmap.read_bytes())
        reference = writer._add_object(stream.flate_encode())
        for font in fonts.values():
            font[NameObject("/ToUnicode")] = reference
        temporary = path.with_suffix(".tmp.pdf")
        writer.write(temporary)
        check_path = temporary
    else:
        check_path = path
    text = "".join("\n".join(page.extract_text() or "" for page in PdfReader(check_path).pages).split())
    if any(token not in text for token in ("师旭辉", "10245501467", "多模态情感分析", "0.6686")):
        raise ValueError("PDF text validation failed: missing Chinese text or final model result")
    if fonts:
        temporary.replace(path)
    print(f"Report PDF text verified; embedded mappings for {len(fonts)} font(s).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", type=Path, default=Path("artifacts/report.pdf"))
    finalize_report(parser.parse_args().pdf)
