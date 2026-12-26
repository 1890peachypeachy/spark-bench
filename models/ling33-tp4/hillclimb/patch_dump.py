"""Add a debug dump to the pinned DSpark speculator. Usage: patch_dump.py IN OUT. Active only while /cache/DUMP exists (rank 0)."""
import sys
s = open(sys.argv[1]).read()
hook = '''
    def propose(self, input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states, *args, **kwargs):
        import os
        want = (
            not kwargs.get("dummy_run", False)
            and os.path.exists("/cache/DUMP")
            and get_tp_group().rank_in_group == 0
        )
        if not want:
            return super().propose(input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states, *args, **kwargs)
        n = input_batch.num_tokens
        ids = self.target_input_buffers.input_ids[:n].cpu().clone()
        aux = [h[:n].float().cpu().clone() for h in (aux_hidden_states or [])]
        last = last_hidden_states[:n].float().cpu().clone()
        out = super().propose(input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states, *args, **kwargs)
        r = input_batch.num_reqs
        q = r * self.num_query_per_req
        slots = self._context_slot_mappings[0][:n].cpu()
        kv = []
        for layer in self.model.model.layers:
            c = layer.self_attn.mla_attn.mla_attn.kv_cache
            flat = c.reshape(-1, c.shape[-1])
            kv.append(flat[slots.clamp(min=0).to(flat.device)].float().cpu())
        self._dump_n = getattr(self, "_dump_n", 0) + 1
        torch.save(dict(ids=ids, aux=aux, last=last, num_reqs=r, ctx_pos=self.context_positions[:n].cpu(), slots=slots, kv=kv,
            ctx=self.hidden_states[:n].float().cpu(), q_ids=self.input_buffers.input_ids[:q].cpu(), q_pos=self.input_buffers.positions[:q].cpu(),
            q_start=self.target_input_buffers.query_start_loc[: r + 1].cpu(), draft=out[:r].cpu()), f"/cache/dump-{self._dump_n:03d}.pt")
        return out
'''
anchor = "    def _try_enable_sharded_sequential_sampling(self) -> None:"
assert s.count(anchor) == 1
s = s.replace(anchor, hook.lstrip("\n") + "\n" + anchor)
compile(s, "speculator", "exec"); open(sys.argv[2], "w").write(s); print("PATCH_OK")
