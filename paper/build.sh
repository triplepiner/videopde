#!/bin/bash
# VideoPDE Paper Build Script
# Usage: cd paper/ && bash build.sh

set -e

PAPER_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PAPER_DIR"

# Copy figures from results directory
echo "Copying figures..."
mkdir -p figures
for fig in pipeline_diagram noise_sensitivity velocity_comparison \
           ensemble_confidence reynolds_degradation denoising_bars \
           forward_validation; do
    if [ -f "../results/figures/${fig}.pdf" ]; then
        cp "../results/figures/${fig}.pdf" figures/
        echo "  + ${fig}.pdf"
    else
        echo "  ! ${fig}.pdf not found"
    fi
done

# Compile LaTeX (3 passes)
echo "Compiling LaTeX..."
pdflatex -interaction=nonstopmode main.tex > /dev/null 2>&1 || true
bibtex main > /dev/null 2>&1 || true
pdflatex -interaction=nonstopmode main.tex > /dev/null 2>&1 || true
pdflatex -interaction=nonstopmode main.tex

if [ -f main.pdf ]; then
    cp main.pdf videopde_paper.pdf
    echo "Done! Output: videopde_paper.pdf"
else
    echo "Compilation failed. Check main.log"
    exit 1
fi

# Create self-contained zip for Overleaf
echo "Creating Overleaf zip..."
zip -r videopde_latex.zip \
    main.tex \
    references.bib \
    tables/ \
    figures/ \
    build.sh \
    README.md \
    -x "*.aux" "*.log" "*.out" "*.bbl" "*.blg" > /dev/null

echo "Overleaf zip: videopde_latex.zip"
