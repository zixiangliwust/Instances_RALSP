# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [3.1.1] - 2026-12-31

### Changed

- Renamed the repository from `Instances_RALSP` to `Instances_Reconfigurable_ALSP`; the GitHub repository name and the `README.md` title now use the new name.
- Renamed the source code archive from `Code  in 10.1371journal.pone.0348884.zip` to `Code in 10.1371journal.pone.0348884.zip` (removed the duplicated space); the archive listing and the Document Index link in `README.md` were updated to the new file name.

## [3.1.0] - 2026-12-26

### Added

- Added `Descriptions of instance set.docx` as the original instance-set description.
- Added DOI-tagged ZIP archives for the source code and experimental results.

### Changed

- Packaged the previously expanded `Code/` and `results/` directories into `Code  in 10.1371journal.pone.0348884.zip` and `Results in 10.1371journal.pone.0348884.zip`; the archive file lists and normalized text contents correspond to the previously tracked files.
- Rewrote `README.md` to align with the DOCX description, the actual `Instances/` directory, and the published PLOS ONE citation.
- Clarified that the 120 benchmark instances correspond to the 2026 PLOS ONE paper, while the earlier Chinese journal paper is a related study reporting 100 test cases.

## [3.0.0] - 2026-03-31

### Added

- Complete repository with full implementation.
- Added source code directory (`Code/`) with RALSP implementation.
- Added experimental results directory (`results/`) with complete data.
- Included quality indicator summaries and Pareto solutions.
- Provided visualization data for paper figures.
- Updated repository structure documentation.

## [2.0.0] - 2026-03-15

### Added

- 120 systematically generated benchmark instances.
- Organized by workstation scale (5, 10, 15, 20, 25, 30 stations).
- Reproducible generation with fixed random seed.
- Added instance generation script.
- Updated instance format with interval time parameter.

## [1.0.0] - 2026-03-01

### Added

- 100 experimental instances (`experimental_data_100_*.txt`).
- Initial benchmark suite.
