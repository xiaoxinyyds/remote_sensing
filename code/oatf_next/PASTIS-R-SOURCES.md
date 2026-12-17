# PASTIS-R · Semantic segmentation subset

This is an unofficial, lossless repack of the semantic segmentation inputs for the 2,433 annotated patches of PASTIS-R. It contains Sentinel-2, Sentinel-1 ascending and descending acquisitions, semantic targets, acquisition metadata, normalization files and checksums. The task does not use instance annotations or unlabelled patches. No source pixel values have been changed. No model weights or user-specific training results are included.

## Dataset attribution

Vivien Sainte Fare Garnot and Loïc Landrieu (2021). [PASTIS-R, Zenodo](https://doi.org/10.5281/zenodo.5735646). Dataset license [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The source dataset's CC BY 4.0 terms apply to the data. The default repository template does not relicense these data.

Contains modified Copernicus Sentinel data. The [PASTIS benchmark](https://github.com/VSainteuf/pastis-benchmark) documents processing by CNES for THEIA and the French IGN parcel data. Please cite the PASTIS and PASTIS-R papers.

- Sainte Fare Garnot and Landrieu (ICCV 2021). Panoptic Segmentation of Satellite Image Time Series with Convolutional Temporal Attention Networks.
- Sainte Fare Garnot, Landrieu and Chehata (2022). [Multi-modal temporal attention models for crop mapping from satellite time series](https://doi.org/10.1016/j.isprsjprs.2022.03.012).

## Training package

[The AnySat implementation](https://github.com/gastruc/AnySat/tree/5f6f475e1a22ce5e3a56a5b18f4ed6d24eca2a4a) is covered by its included MIT license. The project adapts AnySat Base to S2, S1A and S1D, with supervised training from scratch and no SPOT inputs. The dataset license is separate from the code licenses.

Keep every numbered part, PASTIS-R.parts.json and PASTIS-R_AnySat_Base.tar.gz together. Extract the code archive and follow its README. Never decompress a single part in isolation.
