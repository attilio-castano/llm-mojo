"""Compiled MAX Qwen steps using resident pages or a mapped native KV pool."""
import ctypes

import numpy as np
from max.driver import CPU
from max.dtype import DType

from llm_mojo.models.qwen2.max_chat import MaxQwen, buffer, checked_logits, device_page_table, verified_checkpoint


class MaxStep:
    def __init__(self, blocks, max_batch_size=1, mode="stock"):
        self.model = MaxQwen(verified_checkpoint(), capacity=blocks * 128, max_batch_size=max_batch_size, mode=mode)
        self.pages = self.model.pool[0].values[0]
        # The Mojo runner accepts exactly this geometry in token-major order.
        if tuple(self.pages.shape) != (blocks, 2, 24, 128, 2, 64) or self.pages.dtype != DType.bfloat16:
            raise ValueError('unsupported MAX Qwen KV storage geometry')
        self.blocks = blocks
        self.pages_claimed = False

    def claim_pages(self):
        """Bind one EngineCore page ledger to this physical allocation."""
        if self.pages_claimed:
            raise ValueError('MAX pages already belong to an engine pool')
        self.pages_claimed = True
        return self.pages

    def owns_pages(self, pages):
        return pages is self.pages

    def execute_resident(self, ids, offsets, starts, table):
        """Append the packed batch and return one last-token logits row per sequence."""
        tables = np.asarray(table, dtype=np.uint32).reshape(len(starts), -1)
        device_table = device_page_table(tables, self.model.device)
        output = self.model.forward_step(starts, ids, offsets, device_table)
        return checked_logits(output, len(starts))

    def execute(self, ids, offsets, start, table, host_address, elements):
        """Borrow mapped host bytes only for this call. Return a completed host logits row."""
        if elements != self.pages.num_elements or not host_address:
            raise ValueError('mapped Mojo KV storage has the wrong extent')
        mapped = (ctypes.c_uint16 * elements).from_address(host_address)
        native = np.ctypeslib.as_array(mapped).reshape(self.blocks, 24, 2, 128, 2, 64)
        # Swap layer and K/V axes. An independent staging array also keeps a
        # failed MAX step from publishing partially written native KV bytes.
        staging = np.ascontiguousarray(native.swapaxes(1, 2))
        self.pages.inplace_copy_from(buffer(staging, np.uint16).view(DType.bfloat16))
        logits = self.execute_resident(ids, offsets, [start], table)
        completed = self.pages.to(CPU()).view(DType.uint16).to_numpy()
        np.copyto(native, completed.swapaxes(1, 2))
        return logits
