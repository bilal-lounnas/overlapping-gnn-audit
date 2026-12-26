`nocd_repo/`: unmodified source of github.com/shchur/overlapping-community-detection, commit 414856fd0d8f61d5bbeec06deb60c3e7b477a342 (MIT licence, see LICENSE there). Only `models/nocd_adapter.py` touches it, by patching at run time for CPU and current PyTorch.

Stage 2 downloads (2026-12-20, approved by the project lead). Versions and SHA-256 of every file: `DOWNLOADS.json`.

- `dynaresgcn_repo/`: code files of github.com/buet-gd/Deep-DynaResGCN-community (MIT). Data and notebooks were not downloaded.
- `dsfocd_repo/`: code, licence and result files of github.com/SajidHossainKhan01/DSF-OCD (MIT). Its `ocd/recent.py` contains the UCoDe port used here.
- `ucode_repo_reference_only/`: files of github.com/AU-DIS/UCoDe. **No licence: used only by `tests/test_detectors.py` to check the port, never redistributed.**
- `oslom_download/OSLOM2.tar.gz`: from oslom.org over plain HTTP, no published checksum. The archive contains prebuilt Mac objects and a Java program (`copra.jar`); none is used or run.
- `oslom_src/`: the sources from that archive, without the `.jar`, the PDF, Mac metadata and the prebuilt objects. OSLOM's own sources state **GPL-2.0 or later**.
- `oslom_build/`: `build.sh` compiles `oslom_undir.exe` only, with the zig C++ compiler from the `ziglang` Python package. `safe_system.h` replaces OSLOM's `system()` calls (Unix `mkdir`, `rm -r`, `cp`) by safe equivalents limited to OSLOM's own output folder, and refuses anything else. The OSLOM sources themselves are not edited.

All of these are wrapped by `models/detectors.py`.
