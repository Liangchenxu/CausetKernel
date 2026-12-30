# v1.0.0 Release Checklist

This checklist covers the final human actions that cannot be completed safely without a TeX compiler, an authenticated GitHub release page, the Zenodo webhook, or journal submission accounts.

## 1. Final manuscript and PDF

- Review paper/main.tex, paper/references.bib, paper/verified_values.tex, and reports/paper_verification_report.md.
- Re-run the automated numeric and static checks:

      $env:PYTHONPATH = (Get-Location).Path
      & "<causet-python>" -u scripts\verify_paper_numbers.py --refresh
      & "<causet-python>" -u scripts\build_arxiv_bundle.py

- Extract paper/arxiv_submission.tar.gz in a clean directory or upload it to Overleaf.
- Compile with pdflatex -> bibtex -> pdflatex -> pdflatex, or use Overleaf's pdfLaTeX plus BibTeX job.
- Confirm zero LaTeX errors, zero undefined citations, zero undefined cross-references, no missing figure file, and a PDF length in the intended CQG/PRD range.
- Inspect the compiled PDF for page breaks, float placement, table widths, equations, and figure resolution.
- If the compiled paper/main.pdf is accepted, add it to the repository and commit it before creating the release tag.

The current workspace intentionally has no paper/main.pdf because pdflatex, xelatex, latexmk, bibtex, kpsewhich, and tectonic are unavailable.

## 2. Repository release v1.0.0

- Confirm the required phase commits are on main and the working tree is clean:

      git status -s
      git log -n 4 --oneline
      git push origin main

- Create and push an annotated tag:

      git tag -a v1.0.0 -m "CausetKernel v1.0.0"
      git push origin v1.0.0

- On GitHub, create a Release from tag v1.0.0. Use the title "CausetKernel v1.0.0" and include the core findings, verification status, and package contents from README.md.
- Upload paper/arxiv_submission.tar.gz or a locally compiled PDF as a release asset if the journal and arXiv policies permit it.

## 3. Zenodo DOI

- Enable the GitHub repository in the Zenodo GitHub integration before publishing the release.
- Verify that Zenodo reads .zenodo.json and associates the release tag v1.0.0 with the record.
- If the author supplies an ORCID, add it to CITATION.cff as authors[0].orcid with the https://orcid.org/0000-0000-0000-0000 form and to .zenodo.json as creators[0].orcid with the bare 16-character identifier.
- Publish the Zenodo record and copy the assigned version DOI.
- Add the DOI to README.md, CITATION.cff, and any release notes, then commit and push the metadata update.
- Verify the concept DOI and version DOI separately; cite the version DOI for v1.0.0 and retain the concept DOI for future releases.

## 4. arXiv gr-qc submission

- Upload a freshly rebuilt paper/arxiv_submission.tar.gz to arXiv in the gr-qc category.
- Check that the source list contains main.tex, references.bib, verified_values.tex, and the five figures/*.pdf files only.
- Let the arXiv compiler run pdfLaTeX/BibTeX and inspect the generated PDF and processing log for bibliography or reference warnings.
- Verify title, author, affiliation, abstract, license, and no unrelated commercial names before submission.
- Record the arXiv identifier if assigned; do not claim that arXiv acceptance has occurred before a moderator decision.

## 5. CQG/PRD journal submission

- Decide between Classical and Quantum Gravity and Physical Review D after reviewing the compiled page count and journal formatting.
- Prepare the submission cover letter, author declaration, data/code availability statement, and suggested-referee list in the journal portal.
- Confirm all 2026 citations against their arXiv or Zenodo landing pages immediately before submission.
- State the principal limitations explicitly in the cover letter: electric-Weyl-only probe, finite-n spectral uncertainty, finite-background continuum floor, and non-universality of eta_Jac.
- Verify that the five figures are cited in order, all tables have captions, and every numerical claim matches reports/paper_verification_report.md.
- Submit only after a human has inspected the final PDF and the release metadata.
