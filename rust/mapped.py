"""File-backed BF16 rows for the single-worker text graph experiment."""

import ctypes as c
import os
import weakref
from pathlib import Path

import numpy as np
import torch


class Scores:
    def __init__(self):
        lib = c.CDLL(str(Path(__file__).parent / "target/release/libd1_rows.so"))
        ptr = c.c_void_p
        self.probabilities = lib.probabilities
        self.probabilities.argtypes = [
            ptr,
            c.c_size_t,
            ptr,
            c.c_size_t,
            c.c_size_t,
            c.c_double,
            ptr,
        ]
        self.probabilities.restype = c.c_bool

    def readouts(self, logits, forms, temperatures):
        forms = np.ascontiguousarray(forms, dtype=np.int64)
        result = np.empty((len(temperatures), len(forms)), dtype=np.float64)
        for row, temp, out in zip(logits, temperatures, result, strict=True):
            if not self.probabilities(
                row.ctypes.data,
                row.size,
                forms.ctypes.data,
                *forms.shape,
                temp,
                out.ctypes.data,
            ):
                raise ValueError("Invalid compact answer scores")
        return result.tolist()


class MappedRows(Scores):
    def __init__(self, checkpoint, capacity, device):
        super().__init__()
        lib = c.CDLL(str(Path(__file__).parent / "target/release/libd1_rows.so"))
        ptr = c.c_void_p
        lib.rows_open.argtypes = [c.c_char_p]
        lib.rows_open.restype = ptr
        lib.rows_copy.argtypes = [ptr, ptr, c.c_size_t, ptr, c.c_size_t]
        lib.rows_copy.restype = c.c_bool
        lib.rows_close.argtypes = [ptr]
        lib.rows_close.restype = None
        self.handle = lib.rows_open(os.fsencode(checkpoint))
        if not self.handle:
            raise ValueError("Cannot map d1 vocabulary")
        weakref.finalize(self, lib.rows_close, self.handle)
        self.copy = lib.rows_copy
        self.host = torch.empty(
            (max(capacity, 256), 2048), dtype=torch.bfloat16, pin_memory=True
        )
        self.device_rows = torch.zeros(
            (capacity, 2048), dtype=torch.bfloat16, device=device
        )

    def gather(self, ids):
        ids = np.ascontiguousarray(ids, dtype=np.int64)
        out = self.host[: ids.size]
        if not self.copy(
            self.handle, ids.ctypes.data, ids.size, out.data_ptr(), out.nbytes
        ):
            raise ValueError("Invalid vocabulary row or buffer size")
        return out

    def stage(self, ids):
        # The graph always reads this address. Finish the transfer before reusing host memory.
        self.device_rows[: len(ids)].copy_(self.gather(ids))

    def select(self, ids):
        return self.gather(ids).to(self.device_rows.device)
