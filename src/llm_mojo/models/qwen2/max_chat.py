"""Single-conversation adapter for Modular's registered Qwen2 pipeline model."""
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream
from max.driver import Accelerator, Buffer, CPU, DeviceSpec
from max.engine import InferenceSession
from max.graph.weights import load_weights, WeightsFormat
from max.nn.kv_cache.cache_params import BatchCharacteristics, KVCacheAssignments
from max.nn.kv_cache.utils import padded_lut_cols
from max.pipelines.architectures.qwen2.arch import qwen2_arch
from max.pipelines.context import TextContext, TokenBuffer
from max.pipelines.lib import PipelineConfig
from max.pipelines.lib.memory_estimation import MemoryEstimator

from llm_mojo.models.qwen2.assets import CHECKPOINT_FILES, CONTEXT_CAPACITY, store_checkpoint
from llm_mojo.runtime.store import verified

DEFAULT_SYSTEM = 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.'


def buffer(values, dtype=np.uint32):
    return Buffer.from_numpy(np.asarray(values, dtype=dtype))


def checked_logits(output, sequences):
    """Read one finite vocabulary row per sequence before greedy selection."""
    logits = output.to(CPU()).to_numpy()
    if logits.shape != (sequences, 151936) or not np.isfinite(logits).all():
        raise ValueError('invalid next-token logits')
    return logits


def device_page_table(rows, device):
    # MAX vector-loads a whole group of page IDs at once. Pad each row with
    # an in-bounds page ID. Sequence lengths exclude the padding from attention.
    rows = np.asarray(rows, dtype=np.uint32)
    width = rows.shape[1]
    return buffer(np.pad(rows, ((0, 0), (0, padded_lut_cols(width) - width)), mode='edge')).to(device)


class MaxQwen:
    def __init__(self, checkpoint, capacity=CONTEXT_CAPACITY, max_batch_size=1, mode="stock"):
        if mode not in ('stock', 'graph-mlp', 'mojo-activation'):
            raise ValueError(f'unsupported Qwen MAX graph mode: {mode}')
        self.device = Accelerator(0)
        if self.device.api != 'metal':
            raise RuntimeError(f'MAX chat requires Metal, found {self.device.api}')
        weight = checkpoint / 'model.safetensors'
        config = PipelineConfig(models={'main': dict(
            model_path=str(checkpoint), weight_path=[weight], device_specs=[DeviceSpec.accelerator()],
            max_length=capacity, quantization_encoding='bfloat16',
        )}, runtime={'max_batch_size': max_batch_size})
        plan = MemoryEstimator.plan(config, qwen2_arch)
        self.capacity = plan.planned_max_length
        self.session = InferenceSession(devices=[self.device])
        pipeline = qwen2_arch.pipeline_model
        if mode != 'stock':
            from llm_mojo.models.qwen2.max_graph_model import GraphMLPQwen, MojoActivationQwen
            pipeline = {'graph-mlp': GraphMLPQwen, 'mojo-activation': MojoActivationQwen}[mode]
        self.model = pipeline(
            config, self.session, [self.device], config.model.kv_cache, load_weights([weight]),
            memory_plan=plan, max_batch_size=max_batch_size, adapter=qwen2_arch.weight_adapters[WeightsFormat.safetensors],
        )
        params = self.model.kv_params
        pages = (self.capacity + params.page_size - 1) // params.page_size
        self.pool = params.allocate_buffers(pages)
        self.table = device_page_table([range(pages)], self.device)

    def forward(self, start, ids):
        return self.forward_step([start], ids, [0, len(ids)], self.table)

    def forward_step(self, starts, ids, row_offsets, page_table):
        if len(row_offsets) != len(starts) + 1 or row_offsets[0] != 0 or row_offsets[-1] != len(ids):
            raise ValueError('row offsets must partition the scheduled tokens')
        # Step-local views for the Qwen packer. Cached positions come from
        # the KV assignment below, so a decode context only holds one token.
        ids = np.asarray(ids, dtype=np.int64)
        contexts = [
            TextContext(max_length=self.capacity, tokens=TokenBuffer(ids[begin:end]))
            for begin, end in zip(row_offsets, row_offsets[1:])
        ]
        counts = [ctx.tokens.active_length for ctx in contexts]
        max_rows = max(counts)
        max_stop = max(start + count for start, count in zip(starts, counts, strict=True))
        params = self.model.kv_params
        assignment = KVCacheAssignments(
            cache_lengths_by_device=[buffer(starts).to(self.device)],
            lookup_table_by_device=[{str(params.group_id): page_table}],
            max_prompt_length=buffer([max_rows]), max_cache_length=buffer([max_stop]),
            batch_characteristics=BatchCharacteristics(len(starts), max_rows, max_stop),
        )
        kv_inputs = params.build_runtime_inputs([assignment], self.pool)
        inputs = self.model.prepare_initial_token_inputs([contexts], kv_cache_inputs=kv_inputs)
        logits = self.model.execute(inputs).logits
        if logits.device != self.device:
            raise RuntimeError('MAX returned logits on an unexpected device')
        return logits


class ConversationFull(ValueError):
    """The next turn and its reply reservation exceed the model's KV capacity."""


class Conversation:
    def __init__(self, model, tokenizer, system):
        self.model = model
        self.tokenizer = tokenizer
        self.initial = self.encode(f'<|im_start|>system\n{system}<|im_end|>\n')
        self.end = tokenizer.token_to_id('<|im_end|>')
        self.stops = {self.end, tokenizer.token_to_id('<|endoftext|>')}
        self.newline = self.encode('\n')
        self.reset()

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def reset(self):
        self.history = self.initial.copy()
        self.cached = 0
        self.last_prefill = None

    def reply(self, message, maximum, chunk, emit):
        suffix = self.encode(f'<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n')
        history = self.history + suffix
        if len(history) + maximum + 1 + len(self.newline) > self.model.capacity:
            raise ConversationFull('Conversation full. Use /reset or a shorter message or reply limit.')
        # Commit only once the turn finishes. A cancelled turn wrote solely beyond
        # the old logical length, so its cache slots can be overwritten on retry.
        cursor = self.cached
        prefill = len(history) - cursor
        stream = DecodeStream(skip_special_tokens=True)
        output_ids = []
        emitted_chars = 0
        for _ in range(maximum):
            while cursor < len(history):
                stop = min(cursor + chunk, len(history))
                logits = self.model.forward(cursor, history[cursor:stop])
                cursor = stop
            token = int(checked_logits(logits, 1)[0].argmax())
            history.append(token)
            if token in self.stops:
                break
            output_ids.append(token)
            piece = stream.step(self.tokenizer, token)
            if piece:
                emit(piece)
                emitted_chars += len(piece)
        # A reply limit can split a UTF-8 character buffered by DecodeStream.
        tail = self.tokenizer.decode(output_ids)[emitted_chars:]
        if tail:
            emit(tail)
        limited = token not in self.stops
        if token != self.end:
            history.append(self.end)
        history.extend(self.newline)
        self.last_prefill = (self.cached, prefill)
        self.history, self.cached = history, cursor
        return limited


def verified_checkpoint():
    checkpoint = store_checkpoint()
    for name, (size, digest) in CHECKPOINT_FILES.items():
        if not verified(checkpoint / name, size, digest):
            raise ValueError(f'Missing or invalid pinned {name}. Run llm-mojo setup.')
    return checkpoint


def run_chat(workload):
    checkpoint = verified_checkpoint()
    system = Path(workload.system_file).read_text(encoding='utf-8') if workload.system_file else DEFAULT_SYSTEM
    print('Loading Qwen2.5-0.5B-Instruct with MAX…', flush=True)
    tokenizer = Tokenizer.from_file(str(checkpoint / 'tokenizer.json'))
    model = MaxQwen(checkpoint)
    chat = Conversation(model, tokenizer, system)
    print(f'Ready — stock MAX on {model.device.model_name} / {model.device.api}', flush=True)
    print('/reset clears history · /stats shows last prefill · /exit quits', flush=True)
    while True:
        try:
            message = input('\nYou: ')
        except EOFError:
            break
        except KeyboardInterrupt:
            print('\nInput cancelled.')
            continue
        if message == '/exit':
            break
        if message == '/reset':
            chat.reset()
            print('Conversation reset.')
            continue
        if message == '/stats':
            if chat.last_prefill is None:
                print('No completed turn.')
            else:
                cached, rows = chat.last_prefill
                print(f'Last prefill reused {cached} cached tokens and processed {rows} new tokens.')
            continue
        if not message:
            continue
        print('Assistant: ', end='', flush=True)
        try:
            limited = chat.reply(message, workload.max_new_tokens, workload.chunk_rows,
                                 lambda piece: print(piece, end='', flush=True))
            print('\n[Reply limit reached]' if limited else '')
        except KeyboardInterrupt:
            model.device.synchronize()
            print('\nTurn cancelled.')
        except ConversationFull as error:
            print(error)
    print('Goodbye.')
