import http.client
import json
import threading
import unittest
from unittest.mock import patch

import relay


class Identity(unittest.TestCase):
    def setUp(self):
        self.s = relay.Server(("127.0.0.1", 0), relay.Handler)
        threading.Thread(target=self.s.serve_forever, daemon=True).start()
        self.addCleanup(self.s.server_close)
        self.addCleanup(self.s.shutdown)

    def get(self, path):
        c = http.client.HTTPConnection(*self.s.server_address, timeout=3)
        c.request("GET", path)
        r = c.getresponse()
        return r.status, json.loads(r.read())

    @patch("relay.connect")
    def test_switch(self, connect):
        r = connect.return_value.getresponse.return_value
        r.status = 200
        for model in ("one", "two", "spark-local"):
            r.read.return_value = json.dumps({"data":[dict(id=model,max_model_len=123)]}).encode()
            self.assertEqual(self.get("/status?x=1"), (200,dict(active_model=model,alias="spark-local")))
            status, data = self.get("/v1/models?x=1")
            self.assertEqual(status, 200)
            self.assertEqual([x["id"] for x in data["data"]], list(dict.fromkeys(["spark-local", model])))
            self.assertEqual(data["data"][0]["max_model_len"],123)
            self.assertEqual(data["data"][0]["owned_by"],model)
        connect.side_effect = OSError()
        for path in ("/status", "/v1/models"):
            self.assertEqual(self.get(path)[0],503)

    def test_fragments(self):
        chunks = [dict(choices=[dict(delta=dict(tool_calls=[dict(index=0,id="c",function=dict(name="check", arguments="{"))]))]),
                  dict(choices=[dict(delta=dict(tool_calls=[dict(index=0,function=dict(arguments="}"))]),finish_reason="tool_calls")])]
        self.assertEqual(relay.responses.convert(chunks,"model")["output"][0]["arguments"],"{}")
        with self.assertRaises(ValueError):
            relay.responses.convert(chunks[:1],"model")
