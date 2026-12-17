# Website fonts

The website follows Meta-Harness's font families:

- Source Serif 4 Regular and Semibold for headings.
- Source Sans 3 Regular, Semibold, and Bold for body text and emphasis.

The WOFF2 files are served locally. The regular body font and serif subsets
come from Meta-Harness:

- <https://yoonholee.com/meta-harness/assets/fonts/SourceSerif4-Regular-subset.woff2>
- <https://yoonholee.com/meta-harness/assets/fonts/SourceSerif4-Semibold-subset.woff2>
- <https://yoonholee.com/meta-harness/assets/fonts/SourceSans3-Variable-subset.woff2>

Despite its filename, `SourceSans3-Variable-subset.woff2` contains a static
Regular face, so its CSS weight is 400. Semibold (600) and Bold (700) use
separate faces from Adobe's Source Sans repository at revision
`87b37a2daaed80fcb8e8ccb0085c4d72ddade12e`:

- <https://github.com/adobe-fonts/source-sans/blob/87b37a2daaed80fcb8e8ccb0085c4d72ddade12e/WOFF2/TTF/SourceSans3-Semibold.ttf.woff2>
- <https://github.com/adobe-fonts/source-sans/blob/87b37a2daaed80fcb8e8ccb0085c4d72ddade12e/WOFF2/TTF/SourceSans3-Bold.ttf.woff2>

Both families are Adobe fonts licensed under the SIL Open Font License 1.1.
The accompanying `SourceSerif-LICENSE.md` and `SourceSans-LICENSE.md` are from
the respective Adobe repositories:

- <https://github.com/adobe-fonts/source-serif/blob/release/LICENSE.md>
- <https://github.com/adobe-fonts/source-sans/blob/release/LICENSE.md>

Include these licenses when distributing the font files.
