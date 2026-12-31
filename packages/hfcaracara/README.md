<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# hfcaracara

The trained nets that [hfmodem](https://github.com/sstjohn/hfmodem) needs to send and receive
voice over FreeDV (RADE V2), NORA V2 and PACE V1. Install them with hfmodem.

```sh
python3 -m pip install 'hfmodem[caracara]'
```

`hfcaracara.path()` gives the RADE V2 file `caracara.npz` (16-bit floats).
The NORA V2 file `nora.npz` (32-bit floats) and the PACE V1 file `pace.npz` sit beside it.
Older packages without `pace.npz` still work for RADE V2 and NORA V2.

[TRAINING.md](https://github.com/sstjohn/hfmodem/blob/main/packages/hfcaracara/TRAINING.md) says how to make
nets of your own for RADE V2, NORA V2, Mondrian or PACE V1.

The networks in `caracara.npz`, `nora.npz` and `pace.npz` are Copyright 2026 Saul St John (W9SSJ) under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the package's code is AGPL-3.0-only.
