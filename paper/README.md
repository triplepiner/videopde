# VideoPDE Paper

## Quick Build

```bash
cd paper/
bash build.sh
```

This will:
1. Copy figure PDFs from `../results/figures/` into `figures/`
2. Compile the LaTeX document (pdflatex + bibtex, 3 passes)
3. Create `videopde_latex.zip` for Overleaf upload

## Manual Build

```bash
# Copy figures first
mkdir -p figures
cp ../results/figures/*.pdf figures/

# Compile
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## Overleaf Upload

Upload `videopde_latex.zip` directly to Overleaf. It contains:
- `main.tex` — the paper
- `references.bib` — bibliography
- `tables/` — LaTeX table files
- `figures/` — all figure PDFs

## File Structure

```
paper/
├── main.tex          # Main paper
├── references.bib    # Bibliography
├── tables/
│   ├── tab_oracle.tex
│   ├── tab_validation.tex
│   ├── tab_noise.tex
│   └── tab_resolution.tex
├── figures/          # Created by build.sh
│   ├── pipeline_diagram.pdf
│   ├── noise_sensitivity.pdf
│   ├── velocity_comparison.pdf
│   ├── ensemble_confidence.pdf
│   ├── reynolds_degradation.pdf
│   └── denoising_bars.pdf
├── build.sh          # Build script
└── README.md         # This file
```
