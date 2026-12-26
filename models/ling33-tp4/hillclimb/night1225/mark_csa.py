import sys,hashlib
s=sys.stdin.read()
assert hashlib.sha256(s.encode()).hexdigest()=="3419480b98a93a4638b701d6b7ae2d33c850b22fa63777bce3c7b33adad29443"
m="                    self.topk_indices_buffer[start:end],\n                )\n                continue"
assert s.count(m)==1
print(s.replace(m,m.replace("                continue",'''                if not getattr(self, "_ling_logged", False):
                    print("LING_CSA_FUSED_PREFILL_COMPLETED", end-start, flush=True)
                    self._ling_logged = True
                continue''')))
