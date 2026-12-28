<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# hfcaracara

The trained nets that [hfmodem](https://github.com/sstjohn/hfmodem) needs to send and receive
voice over FreeDV (RADE V2). Install them with hfmodem:

```sh
python3 -m pip install 'hfmodem[caracara]'
```

`hfcaracara.path()` gives the file, a NumPy `.npz` archive of 16-bit floating-point arrays.

[TRAINING.md](https://github.com/sstjohn/hfmodem/blob/main/packages/hfcaracara/TRAINING.md) says how to make
nets of your own.

The networks in `caracara.npz` are Copyright 2026 Saul St John (W9SSJ) under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the package's code is AGPL-3.0-only.
