# AnySat upstream source

The historical notes below describe the parent PASTIS-R project. For Ghana and SICKLE see `adapters/anysat_dual.py`. It uses S2 and one S1 stream, with three radar channels for Ghana and two for SICKLE.

Commit `5f6f475e1a22ce5e3a56a5b18f4ed6d24eca2a4a` under the MIT license.

Unmodified source files are from `src/models/networks`. The local adapter uses the author PASTIS segmentation preset architecture and untrained weights, omits SPOT, retains both SAR paths with three bands each, uses the project chip and label protocol, and excludes padding before the temporal projector. Row chunking and activation checkpointing bound memory. The upstream PyTorch attention backend is selected without requiring FlashAttention. [Author repository](https://github.com/gastruc/AnySat/tree/5f6f475e1a22ce5e3a56a5b18f4ed6d24eca2a4a)
