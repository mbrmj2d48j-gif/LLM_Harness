import io
import json
import threading
import unittest
from unittest.mock import patch
import ollama_client as client


def response(data):
    return io.BytesIO(json.dumps(data).encode())


class UnloadTests(unittest.TestCase):
    def test_waits_until_selected_model_absent(self):
        with patch.object(client, '_post', return_value=response({'done': True})) as post, \
             patch.object(client.urllib.request, 'urlopen', side_effect=[
                 response({'models': [{'name': 'target:latest'}]}),
                 response({'models': [{'name': 'other:latest'}]})]) as ps:
            self.assertTrue(client.unload_model('target', threading.Event()))
            self.assertEqual(ps.call_count, 2)
            self.assertEqual(post.call_args.args[1], {'model': 'target', 'keep_alive': 0, 'stream': False})

    def test_invalid_status_fails_closed(self):
        with patch.object(client, '_post', return_value=response({'done': True})), \
             patch.object(client.urllib.request, 'urlopen', return_value=response({})):
            with self.assertRaises(RuntimeError):
                client.unload_model('target', threading.Event())

    def test_stop_skips_unload(self):
        event = threading.Event()
        event.set()
        with patch.object(client, '_post') as post:
            self.assertFalse(client.unload_model('target', event))
            post.assert_not_called()

    def test_unload_rejected(self):
        with patch.object(client, '_post', return_value=response({'error': 'busy'})):
            with self.assertRaises(RuntimeError):
                client.unload_model('target', threading.Event())
