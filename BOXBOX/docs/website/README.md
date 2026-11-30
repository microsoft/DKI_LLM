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

Publish `index.html`, `styles.css`, `site.js`, `favicon.svg`, `figures/`, and
`fonts/` to a static host. Asset paths are relative, supporting both root and
project-path hosting. GitHub Pages deployments should include an empty
`.nojekyll` file.

The project website is available at <https://aka.ms/boxbox>.
