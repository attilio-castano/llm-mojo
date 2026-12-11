"""Opt-in Metal integration test using the checkpoint installed by setup."""
import csv
import json
import os
import subprocess
import tempfile
from pathlib import Path
import unittest
from unittest.mock import Mock, patch


@unittest.skipUnless(os.environ.get('LLM_MOJO_TEST_MAX_CHAT') == '1', 'requires MAX chat extra and Metal')
class StockMaxChatTests(unittest.TestCase):
    def test_invalid_logits_leave_the_previous_turn_intact(self):
        import numpy as np
        from llm_mojo.models.qwen2 import max_chat as chat

        tokenizer = chat.Tokenizer.from_file(str(chat.store_checkpoint() / 'tokenizer.json'))
        model = Mock(capacity=4096)
        conversation = chat.Conversation(model, tokenizer, chat.DEFAULT_SYSTEM)
        valid = np.zeros((1, 151936), dtype=np.float32)
        valid[0, conversation.end] = 1
        model.forward.return_value = chat.buffer(valid, np.float32)
        conversation.reply('first', 1, 256, self.fail)
        previous = conversation.history.copy(), conversation.cached, conversation.last_prefill

        for bad in (np.nan, np.inf, -np.inf, 'wrong width', 'extra row'):
            with self.subTest(bad=bad):
                logits = valid.copy()
                if bad == 'wrong width':
                    logits = logits[:, :-1]
                elif bad == 'extra row':
                    logits = np.repeat(logits, 2, axis=0)
                else:
                    logits[0, 3] = bad
                model.forward.return_value = chat.buffer(logits, np.float32)
                with self.assertRaisesRegex(ValueError, 'invalid next-token logits'):
                    conversation.reply('follow-up', 1, 256, self.fail)
                self.assertEqual((conversation.history, conversation.cached, conversation.last_prefill), previous)

    def test_all_decoder_layers_trace_the_selected_mlp(self):
        from llm_mojo.models.qwen2 import max_chat as chat, max_mlp

        for mode, layer_type, expected_ops in (
            ('graph-mlp', max_mlp.GraphMLP, 0),
            ('mojo-activation', max_mlp.CustomActivationMLP, 24),
        ):
            with self.subTest(mode=mode):
                layers = set()
                custom_calls = []
                call_layer = layer_type.__call__
                custom = max_mlp.ops.custom

                def trace_layer(layer, *args, **kwargs):
                    layers.add(id(layer))
                    return call_layer(layer, *args, **kwargs)

                def trace_custom(name, *args, **kwargs):
                    if name == 'llm_mojo_bf16_swiglu':
                        custom_calls.append(name)
                    return custom(name, *args, **kwargs)

                with patch.object(layer_type, '__call__', trace_layer), patch.object(max_mlp.ops, 'custom', trace_custom):
                    chat.MaxQwen(chat.store_checkpoint(), capacity=256, max_batch_size=2, mode=mode)
                self.assertEqual(len(layers), 24)
                self.assertEqual(len(custom_calls), expected_ops)

    def test_public_batch_matches_independent_stock_conversations(self):
        from llm_mojo._repository import environment_tool
        from llm_mojo.models.qwen2 import max_chat as chat

        prompts = ('Reply with just the word mango.', 'Reply with just the word plum.')
        result = subprocess.run([environment_tool('llm-mojo'), 'batch', '--mode', 'mojo-activation',
                                 '--max-new-tokens', '8', *prompts], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        records = sorted((json.loads(line) for line in result.stdout.splitlines()), key=lambda row: row['request_id'])
        self.assertEqual([row['request_id'] for row in records], [0, 1])
        checkpoint = chat.store_checkpoint()
        tokenizer = chat.Tokenizer.from_file(str(checkpoint / 'tokenizer.json'))
        model = chat.MaxQwen(checkpoint)
        for row, prompt in zip(records, prompts, strict=True):
            conversation = chat.Conversation(model, tokenizer, chat.DEFAULT_SYSTEM)
            pieces = []
            limited = conversation.reply(prompt, 8, 256, pieces.append)
            # The final model call consumed every token before its prediction.
            start = sum(conversation.last_prefill)
            selected = conversation.history[start:conversation.cached + 1]
            self.assertEqual(row['token_ids'], selected)
            self.assertEqual(row['reply'], ''.join(pieces))
            self.assertEqual(row['finish_reason'], 'length' if limited else 'stop')

    def test_engine_prefix_reuse_and_reset_through_public_chat(self):
        from llm_mojo._repository import environment_tool

        # Exactly one complete 128-token page is reusable on the follow-up.
        first = ' OK' * 128 + ' My code word is mango. Reply OK.'
        dialogue = '\n'.join((first, 'What was my code word? Answer in one word.', '/stats',
                              '/reset', '/stats', first, '/exit', ''))
        command = [environment_tool('llm-mojo'), 'chat', '--backend', 'max', '--max-new-tokens', '6',
                   '--chunk-rows', '64']
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / 'events.tsv'

            def run(*args):
                result = subprocess.run([*command, *args], input=dialogue, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                return result.stdout

            direct = run()
            hosted = run('--engine', '--prefix-cache', '--report', str(report))
            def replies(text):
                return [line.split('Assistant: ', 1)[1] for line in text.splitlines() if 'Assistant: ' in line]

            self.assertEqual(len(replies(hosted)), 3)
            self.assertEqual(replies(hosted), replies(direct))
            self.assertEqual(replies(hosted)[0], replies(hosted)[2])
            self.assertIn('128 cached tokens', hosted)
            self.assertIn('No completed turn.', hosted)
            with report.open() as stream:
                records = list(csv.DictReader(stream, delimiter='\t'))

            def values(event):
                return [row['value'] for row in records if row['event'] == event]

            self.assertEqual(values('engine_mode'), ['max/stock/prefix-cache-v1'])
            self.assertEqual(values('prefix_cache_hit_tokens'), ['0', '128', '0'])
            self.assertEqual(values('engine_live'), ['0'] * 3)
            self.assertEqual(values('kv_owned'), ['0'] * 3)
            self.assertEqual(values('prefix_cache_closed'), ['0'])
            self.assertEqual(values('submitted'), values('engine_rows'))

    def test_cached_followup_across_page_boundary_matches_full_prefill(self):
        from llm_mojo.models.qwen2 import max_chat as chat

        checkpoint = chat.store_checkpoint()
        tokenizer = chat.Tokenizer.from_file(str(checkpoint / 'tokenizer.json'))
        model = chat.MaxQwen(checkpoint)
        conversation = chat.Conversation(model, tokenizer, chat.DEFAULT_SYSTEM)
        # Leave a partial page after crossing the first page boundary.
        message = 'Remember the code word mango.' + ' OK' * model.model.kv_params.page_size
        conversation.reply(message, 2, 48, lambda _: None)
        prefix = conversation.cached
        self.assertGreater(prefix, model.model.kv_params.page_size)

        with patch.object(model, 'forward', wraps=model.forward) as forward:
            conversation.reply('What was the code word?', 1, 48, lambda _: None)
        forward.assert_called_once()
        start, suffix = forward.call_args.args
        self.assertEqual(start, prefix)
        prompt = conversation.history[:conversation.cached]
        self.assertEqual(suffix, prompt[prefix:])
        # Recompute every position from zero. This reads no prior KV entries.
        logits = model.forward(0, prompt).to(chat.CPU()).to_numpy()
        self.assertEqual(conversation.history[len(prompt)], int(logits.argmax()))
        conversation.reset()
        self.assertEqual(conversation.cached, 0)
        self.assertEqual(conversation.history, conversation.initial)
