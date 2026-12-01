# Third-Party Notices

BLIP-3D builds on third-party code that retains its own copyright and license terms.

- **TRELLIS.2** is included as a Git submodule at `third_party/TRELLIS.2`, pinned to the [BLIP-3D fork](https://github.com/weikaih04/TRELLIS.2). Its license and notices are in that submodule. The fork contains project-specific conditioning and kernel changes.
- **ROAD** code is adapted or vendored under `blip3d/models/road/` and `blip3d/losses/road.py` from [H-EmbodVis/ROAD](https://github.com/H-EmbodVis/ROAD), revision `c84739164df2698ce1da63caecffcd9b`. The original [Apache 2.0 license](blip3d/models/road/upstream_licenses/ROAD_LICENSE.txt) and [NOTICE](blip3d/models/road/upstream_licenses/ROAD_NOTICE.txt) are included. Uni3D-derived portions retain the [Uni3D MIT license](blip3d/models/road/upstream_licenses/UNI3D_LICENSE.txt).
- `data_toolkit/blender/batch_cond.py` is derived from `data_toolkit/blender_script/render_cond.py` of TRELLIS.2 (MIT License, Copyright (c) Microsoft Corporation).

Qwen3-VL, DINOv3, and Uni3D model weights are external dependencies, not included in this code repository. Their providers' terms apply. The BLIP-3D license does not relicense third-party code or weights.
