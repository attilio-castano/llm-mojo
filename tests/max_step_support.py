"""Independent stock-MAX execution and layout checks for the Mojo runner probe."""
import ctypes
import gzip
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from max.driver import CPU, Buffer
from max.dtype import DType


def fixture_cases():
    directory = Path('tests/fixtures/decoder_layer')
    evidence = (directory / 'development.json.gz').read_bytes()
    checksum = json.loads((directory / 'checksums.json').read_text())['evidence_sha256']
    assert hashlib.sha256(evidence).hexdigest() == checksum
    return json.loads(gzip.decompress(evidence))['cases']


class CheckedSteps:
    def __init__(self, bridge, device_name, *, capture_pages=True):
        self.bridge = bridge
        self.ids = fixture_cases()['checkpoint_0']['token_ids']
        assert len(self.ids) == 30
        model = bridge.model
        assert model.device.model_name == device_name and model.device.api == 'metal'
        self.logits, self.page = [], []
        if capture_pages:
            self.clear_working_cache()
        for start, stop in [(0, 29), (29, 30)]:
            self.logits.append(model.forward(start, self.ids[start:stop]).to(CPU()).to_numpy().copy())
            if capture_pages:
                page = bridge.pages.to(CPU()).view(DType.uint16).to_numpy()[0]
                self.page.append(page.swapaxes(0, 1).copy())  # Native [layer, K/V, slot, head, dim].
        cold = model.forward(0, self.ids).to(CPU()).to_numpy()
        assert cold.argmax() == self.logits[-1].argmax()
        if capture_pages:
            np.testing.assert_array_equal(self.page[0][:, :, :29], self.page[1][:, :, :29])
        self.completed = 0

    def clear_working_cache(self):
        pages = self.bridge.pages
        pages.inplace_copy_from(Buffer.zeros(shape=pages.shape, dtype=pages.dtype, device=pages.device))

    def check_inputs(self, ids, offsets, start, table):
        i = self.completed
        stop = (29, 30)[i]
        assert start == (0, 29)[i] and ids == self.ids[start:stop]
        assert offsets == [0, len(ids)] and table == [1]

    def check_logits(self, logits):
        np.testing.assert_array_equal(logits.view(np.uint32), self.logits[self.completed].view(np.uint32))
        self.completed += 1

    def execute(self, ids, offsets, start, table, host_address, elements):
        self.check_inputs(ids, offsets, start, table)
        # Erase even the prior MAX scratch prefix. The append must use the
        # canonical KV returned through the Mojo pool after prefill.
        self.clear_working_cache()
        logits = self.bridge.execute(ids, offsets, start, table, host_address, elements)
        self.check_logits(logits)
        return logits

    def check_pool(self, address, elements):
        i = self.completed - 1
        mapped = (ctypes.c_uint16 * elements).from_address(address)
        native = np.ctypeslib.as_array(mapped).reshape(2, 24, 2, 128, 2, 64)
        assert not native[0].any()
        np.testing.assert_array_equal(native[1], self.page[i])
        assert native[1][:, :, (28, 29)[i]].any()
        assert not native[1][:, :, (29, 30)[i]:].any()
        print(f'step={i+1} greedy={self.logits[i].argmax()} matching_logits={self.logits[i].size}'
              f' matching_page=1 page_sha256={hashlib.sha256(native[1].tobytes()).hexdigest()}', flush=True)


def checked_resident_call(bridge, pages, ids, offsets, starts, table):
    model = bridge.model
    assert model.pool[0].values[0] is pages and pages.device == model.device
    # Catch reintroduction of the staged runner's two whole-pool transfers.
    # Metadata uploads and logits downloads still go through the real driver.
    transfer, copy_into = Buffer.to, Buffer.inplace_copy_from

    def checked_transfer(source, device):
        assert source is not pages, 'resident step transferred its KV pool'
        return transfer(source, device)

    def checked_copy(dest, source):
        assert dest is not pages and source is not pages, 'resident step copied its KV pool'
        return copy_into(dest, source)

    packer = model.model.batch_processor
    with (patch.object(Buffer, 'to', checked_transfer), patch.object(Buffer, 'inplace_copy_from', checked_copy),
          patch.object(packer, 'prepare_initial_token_inputs', wraps=packer.prepare_initial_token_inputs) as pack,
          patch.object(model.model, 'execute', wraps=model.model.execute) as execute):
        logits = bridge.execute_resident(ids, offsets, starts, table)
    pack.assert_called_once()
    contexts, = pack.call_args.args[0]
    for ctx, begin, end in zip(contexts, offsets[:-1], offsets[1:], strict=True):
        # A cached row carries only the active suffix, including after crossing a page.
        np.testing.assert_array_equal(ctx.tokens.all, ids[begin:end])
    execute.assert_called_once()
    inputs, = execute.call_args.args
    np.testing.assert_array_equal(inputs.tokens.to(CPU()).to_numpy(), ids)
    np.testing.assert_array_equal(inputs.input_row_offsets.to(CPU()).to_numpy(), offsets)
    assert model.pool[0].values[0] is pages
    return logits


class CheckedResidentSteps(CheckedSteps):
    def __init__(self, bridge, device_name):
        super().__init__(bridge, device_name, capture_pages=False)
        self.pages = bridge.model.pool[0].values[0]
        assert self.pages.device == bridge.model.device

    def execute_resident(self, ids, offsets, starts, table):
        start, = starts
        self.check_inputs(ids, offsets, start, table)
        model = self.bridge.model
        assert model.pool[0].values[0] is self.pages
        if start:
            # Overwrite only reference page 0 after the Mojo prefill on page 1.
            # A follow-up that silently uses the identity table must now differ.
            model.forward(0, self.ids[:start][::-1])
            wrong_page = model.forward(start, ids).to(CPU()).to_numpy()
            assert not np.array_equal(wrong_page, self.logits[self.completed])
        logits = checked_resident_call(self.bridge, self.pages, ids, offsets, starts, table)
        self.check_logits(logits)
        print(f'resident step={self.completed} page={table[0]} past={start} new={len(ids)}'
              f' greedy={logits.argmax()} matching_logits={logits.size}', flush=True)
        return logits


def stock_pair(model, sequences, *, mixed=False, paired_followup=False):
    """Let stock MAX allocate the pages and pack the two requests independently of Mojo."""
    from max.pipelines.context import TextContext, TokenBuffer
    from max.pipelines.kv_cache import PagedKVCacheManager

    pipeline = model.model
    page_size = pipeline.kv_params.page_size
    pages = sum((len(ids) + page_size - 1) // page_size for ids in sequences)
    cache = PagedKVCacheManager(pipeline.kv_params, model.session, total_num_pages=pages, max_batch_size=2)
    contexts = [TextContext(max_length=model.capacity, tokens=TokenBuffer(np.array(ids[:-1], dtype=np.int64)))
                for ids in sequences]
    for context in contexts:
        cache.claim(context)
    rows = []
    schedule = ((0,), (0, 1)) if mixed else ((0, 1), (1, 0))
    if paired_followup:
        schedule += ((0, 1),)
    for step, indices in enumerate(schedule):
        order = [contexts[i] for i in indices]
        for context in order:
            cache.alloc(context)
        inputs = pipeline.prepare_initial_token_inputs([order], cache.runtime_inputs([order]))
        rows.append(pipeline.execute(inputs).logits.to(CPU()).to_numpy().copy())
        if step + 1 < len(schedule):
            for row, i in enumerate(indices):
                token = int(rows[step][row].argmax()) if mixed else sequences[i][-1]
                contexts[i].update(token)
                cache.step(contexts[i])
    for context in contexts:
        cache.release(context)
    return rows


class CheckedPairedSteps:
    """Use page 0 for each standalone reference and pages 1 and 2 for the paired calls."""

    def __init__(self, bridge, device_name):
        self.bridge = bridge
        model = bridge.model
        assert model.device.model_name == device_name and model.device.api == 'metal'
        self.pages = bridge.pages
        cases = fixture_cases()
        self.ids = [cases[f'checkpoint_{i}']['token_ids'] for i in range(2)]
        self.reference = []
        for ids in self.ids:
            prefill = model.forward(0, ids[:-1]).to(CPU()).to_numpy()[0].copy()
            followup = model.forward(len(ids) - 1, ids[-1:]).to(CPU()).to_numpy()[0].copy()
            self.reference.append((prefill, followup))
        self.stock = stock_pair(model, self.ids)
        self.completed = 0

    def execute_resident(self, ids, offsets, starts, table):
        step = self.completed
        order = [0, 1] if step == 0 else [1, 0]
        chunks = [self.ids[i][:-1] if step == 0 else self.ids[i][-1:] for i in order]
        assert ids == chunks[0] + chunks[1] and offsets == [0, len(chunks[0]), len(ids)]
        assert starts == ([0, 0] if step == 0 else [len(self.ids[i]) - 1 for i in order])
        assert table == [i + 1 for i in order]
        logits = checked_resident_call(self.bridge, self.pages, ids, offsets, starts, table)
        np.testing.assert_array_equal(logits.view(np.uint32), self.stock[step].view(np.uint32))
        for row, sequence in enumerate(order):
            expected = self.reference[sequence][step]
            actual = logits[row]
            assert expected.shape == actual.shape and actual.dtype == expected.dtype == np.float32
            equal = np.count_nonzero(actual.view(np.uint32) == expected.view(np.uint32))
            delta = actual - expected
            print(f'step={step+1} fixture={sequence} page={table[row]} cached={starts[row]} new={len(chunks[row])}'
                  f' greedy={actual.argmax()}/{expected.argmax()} exact={equal}/{expected.size}'
                  f' max_abs={np.abs(delta).max():.8g} rms={np.sqrt(np.mean(delta**2)):.8g}', flush=True)
        self.completed += 1
        return logits


class CheckedMixedSteps:
    def __init__(self, bridge, device_name, cross_page=False):
        self.bridge = bridge
        self.pages = bridge.pages
        assert bridge.model.device.model_name == device_name and bridge.model.device.api == 'metal'
        cases = fixture_cases()
        self.cross_page = cross_page
        a = cases['checkpoint_2']['token_ids'][:129] if cross_page else cases['checkpoint_0']['token_ids']
        self.ids = [a, cases['checkpoint_1']['token_ids']]
        self.stock = stock_pair(bridge.model, self.ids, mixed=True, paired_followup=cross_page)
        self.completed = 0

    def execute_resident(self, ids, offsets, starts, table):
        a, b = self.ids
        if self.completed == 0:
            assert ids == a[:-1] and offsets == [0, len(ids)] and starts == [0] and table == [1]
        elif self.completed == 1:
            assert ids == [int(self.stock[0][0].argmax())] + b[:-1]
            assert offsets == [0, 1, len(ids)] and starts == [len(a) - 1, 0]
            assert table == ([1, 3, 2, 2] if self.cross_page else [1, 2])
        else:
            assert self.cross_page and self.completed == 2
            assert ids == self.stock[1].argmax(axis=1).tolist()
            assert offsets == [0, 1, 2] and starts == [129, 40] and table == [1, 3, 2, 2]
        logits = checked_resident_call(self.bridge, self.pages, ids, offsets, starts, table)
        expected = self.stock[self.completed]
        assert logits.shape == expected.shape == (len(starts), 151936)
        assert logits.dtype == expected.dtype == np.float32
        np.testing.assert_array_equal(logits.view(np.uint32), expected.view(np.uint32))
        width = len(table) // len(starts)
        for row, start in enumerate(starts):
            page = table[row * width + start // 128]
            print(f'step={self.completed+1} page={page} cached={starts[row]} new={offsets[row+1]-offsets[row]}'
                  f' greedy={logits[row].argmax()} matching_stock_logits={logits.shape[1]}', flush=True)
        self.completed += 1
        return logits


class CheckedEngineSteps(CheckedMixedSteps):
    """Compare engine-scheduled batches with the pipeline's own cache manager and batch processor."""

    def __init__(self, bridge, device_name):
        super().__init__(bridge, device_name, cross_page=True)
        self.model = bridge.model
        self.first_page = None
        self.tables = None

    def owns_pages(self, pages):
        return self.bridge.owns_pages(pages)

    def execute_resident(self, ids, offsets, starts, table):
        a, b = self.ids
        if self.completed == 0:
            assert ids == a[:-1] and offsets == [0, 128] and starts == [0] and len(table) == 1
            self.first_page = table[0]
        elif self.completed == 1:
            assert ids == [int(self.stock[0][0].argmax())] + b[:-1]
            assert offsets == [0, 1, 41] and starts == [128, 0]
            assert len(table) == 4 and table[0] == self.first_page and len(set(table[:3])) == 3
            self.tables = table.copy()
        else:
            assert self.completed == 2 and ids == self.stock[1].argmax(axis=1).tolist()
            assert offsets == [0, 1, 2] and starts == [129, 40] and table == self.tables
        logits = checked_resident_call(self.bridge, self.pages, ids, offsets, starts, table)
        np.testing.assert_array_equal(logits.view(np.uint32), self.stock[self.completed].view(np.uint32))
        if self.completed == 1:
            for seq, row in enumerate(logits):
                print(f'mixed row={seq} cached={starts[seq]} new={offsets[seq+1]-offsets[seq]} '
                      f'greedy={row.argmax()} matching_stock_logits={row.size} '
                      f'sha256={hashlib.sha256(row.tobytes()).hexdigest()}', flush=True)
        self.completed += 1
        return logits


def compare_engine_graphs(stock, graph, custom):
    for step, (control, candidate, mojo) in enumerate(zip(stock, graph, custom, strict=True), 1):
        np.testing.assert_array_equal(control.view(np.uint32), candidate.view(np.uint32))
        np.testing.assert_array_equal(candidate.view(np.uint32), mojo.view(np.uint32))
        for row, (left, right) in enumerate(zip(control, candidate, strict=True)):
            print(f'step={step} row={row} stock_token={left.argmax()} graph_token={right.argmax()} '
                  f'graph_vs_stock_max_abs={np.abs(left-right).max():.8g} '
                  f'graph_vs_custom_matching_logits={right.size}', flush=True)
