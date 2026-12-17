# BOXBOX research website

A standalone research page built with HTML, CSS, and JavaScript. Open
`index.html` or serve this directory with a static web server. The page includes
paper figures, results, and a BibTeX entry with a Copy button.

## Contents

- `index.html` contains the research text, tables, links, and citation.
- `styles.css` controls layout and typography. `site.js` handles section tracking
  and citation copying.
- `figures/` contains the exported SVG figures. `figure-sources.json` records
  their source revision, conversion, dimensions, and checksums.
- `favicon.svg` embeds a cropped helmet from the paper's racing-driver mascot.
- `fonts/` contains Source Serif 4, Source Sans 3, and their license notices.

Figures and results come from the [BOXBOX paper](https://arxiv.org/abs/2611.09218).
The CCC trajectory illustrates an exploratory run outside the matched
main-results cohort. Preserve this scope and the distinction between total model
cost and mean task-level speedup per dollar when editing the page.

## Validate and publish

From this directory:

```bash
python3 scripts/check-site.py
```

The check validates internal anchors, relative assets, image alternative text,
and figure checksums. Also inspect desktop and mobile layouts and test the Copy
button in a browser after changing presentation or interaction code.

## GitHub Pages

The website is hosted at <https://microsoft.github.io/DKI_LLM/boxbox/> in
[microsoft/DKI_LLM](https://github.com/microsoft/DKI_LLM). GitHub Pages serves
the `docs/` directory of that repository's `main` branch.

Website updates enter the BOXBOX `release/public` branch before being
synchronized into `DKI_LLM/BOXBOX/docs/website/`. This directory is the public
source, including the figure manifest and site checker.

After validation, copy `index.html`, `styles.css`, `site.js`, `favicon.svg`,
`figures/`, and `fonts/` to `DKI_LLM/docs/boxbox/`, and include an empty
`.nojekyll` file there. Do not deploy this README, the figure manifest, or
`scripts/`. Keep the source and deployed files identical in the same commit.
Preserve `DKI_LLM/docs/.nojekyll` and all other project directories.

Pushing to `main` rebuilds the Pages site. Asset paths are relative, supporting
the `/DKI_LLM/boxbox/` project path without a build step. Check the deployed
page and its images, fonts, navigation, and Copy button after publication.
