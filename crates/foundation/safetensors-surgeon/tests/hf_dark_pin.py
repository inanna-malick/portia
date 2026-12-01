"""Stock CPU Qwen3.5 oracle for installed private Householder registers."""
import json
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer, models
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig


def prepare_pin(root):
    torch.manual_seed(8721)
    config = Qwen3_5TextConfig(
        vocab_size=96, hidden_size=32, intermediate_size=32, num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"], num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, linear_num_key_heads=1,
        linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
        linear_conv_kernel_dim=4, tie_word_embeddings=True, pad_token_id=None,
        eos_token_id=95,
    )
    model = Qwen3_5ForCausalLM(config).eval()
    embed = model.get_input_embeddings().weight
    # A dense common mean is the explicit precondition of this direct positive
    # rail. Every lexical coordinate and every backbone writer stays populated.
    # A second seed pairs two ordinary rows antipodally as a refusal control.
    embed.add_(0.025 * torch.randn(1, 32))
    model.model.layers[0].linear_attn.norm.weight.copy_(torch.linspace(0.85, 1.55, 8))
    model.model.layers[0].input_layernorm.weight.copy_(torch.linspace(-0.15, 0.25, 32))
    model.bfloat16()
    assert torch.linalg.matrix_rank(embed.float()) == config.hidden_size
    assert model.get_output_embeddings().weight.data_ptr() == embed.data_ptr()
    base = root / "base"
    model.save_pretrained(base)
    cfg = json.loads((base / "config.json").read_text())
    cfg["_name_or_path"] = "custom/qwen3.5"
    (base / "config.json").write_text(json.dumps(cfg))
    (base / "tokenizer_config.json").write_text("{}")
    names = ["open_both", "done_a", "done_b", "close", "read", "hold", "cancel", "open_a", "open_b", "read_b"]
    names += [f"ordinary_{i}" for i in range(len(names), config.vocab_size)]
    Tokenizer(models.BPE({s: i for i,s in enumerate(names)}, [])).save(str(base / "tokenizer.json"))
    directions = [(embed[a].float()-embed[b].float()).tolist() for a,b in [(10,11),(12,13)]]
    (root / "readout.json").write_text(json.dumps(directions))
    import shutil
    refusal = root / "antipodal"
    shutil.copytree(base, refusal)
    embed[17].copy_(-embed[16])
    model.save_pretrained(refusal)
    shutil.copyfile(base / "config.json", refusal / "config.json")



def load(path, dtype):
    model, info = Qwen3_5ForCausalLM.from_pretrained(
        path, dtype=dtype, local_files_only=True, attn_implementation="eager", output_loading_info=True)
    assert all(not v for v in info.values()), info
    model.eval()
    assert model.get_input_embeddings().weight.data_ptr() == model.get_output_embeddings().weight.data_ptr()
    return model


def verify_pin(root):
    base = load(root / "base",torch.bfloat16)
    live = load(root / "pinned",torch.bfloat16)
    fp = load(root / "pinned",torch.float32)
    from safetensors import safe_open
    with safe_open(root / "pinned/model.safetensors", framework="pt") as st:
        assert "lm_head.weight" not in st.keys()
    assert torch.equal(base.get_input_embeddings().weight, live.get_input_embeddings().weight)
    kbase = base.config.linear_num_value_heads
    group = kbase // base.config.linear_num_key_heads
    heads = [kbase, kbase+group]
    def state(output):
        # Never compare aliases of a cache that stock decode mutates in place.
        return output.cache.get_recurrent_state(0)[0, heads, 0, :].detach().float().clone()
    def forward(model, ids, cache=None):
        return model(torch.tensor([ids]), cache=cache, use_cache=True)
    start=time.perf_counter()
    holds=([5,18,32,57,73]*200)
    # Fresh BF16 real checkpoint, tied final logits at *every* disarmed position.
    disarmed=[0,1,7,2]+holds
    actual=forward(live,disarmed).logits.float()
    reference=forward(base,disarmed).logits.float()
    disarmed_max=(actual-reference).abs().max().item()
    assert disarmed_max <= 1e-3, disarmed_max
    assert actual.std().item()>0.01
    # Unequal per-channel gains, changing token energies, and crossed writes.
    opened=state(forward(fp,[0]))
    closed=state(forward(fp,[0,3]))
    assert torch.all(opened[:,0]>6) and torch.all(closed[:,1]>6), (opened,closed)
    assert torch.all(opened[:,0]>opened[:,1]+5) and torch.all(closed[:,1]>closed[:,0]+5)
    # Both symbols have the same signed class norm, with nonzero ballast.
    assert torch.all(opened[:,2]>1) and torch.all(closed[:,2]>1)
    relative=[]; sibling=[]
    for overwrite in [1,2]:
        prefix=[0,overwrite]
        initial=forward(fp,prefix)
        expected=state(initial)
        sibling.append((expected[2-overwrite]-opened[2-overwrite]).abs().max().item())
        for kind in ["cached","chunked"]:
            if kind=="cached":
                out=forward(fp,prefix)
                for tok in holds:
                    out=forward(fp,[tok],out.cache)
            else:
                out=forward(fp,prefix+holds)
            delta=(state(out)-expected).norm(dim=-1)/expected.norm(dim=-1)
            relative.append(delta.max().item())
    assert max(relative)<=1e-6 and max(sibling)<=1e-6,(relative,sibling)
    # Four writes, distinct read addresses, and a shared span-close exercise the
    # stock greedy decoder. No Python logits processor, mask, or model hooks.
    recoveries=0
    for seq, expected in [([0],(10,12)),([0,1],(11,12)),([0,2],(10,13)),
            ([0,3],(11,13)),([0,3,7],(10,13)),([0,6,8],(11,12))]:
        for read,token in zip([4,9],expected):
            prompt=torch.tensor([seq+holds+[read]])
            out=live.generate(prompt,max_new_tokens=1,do_sample=False,pad_token_id=95)
            assert out[0,-1].item()==token,(seq,read,token,out[0,-1].item())
            recoveries+=1
    print(json.dumps({"native_fp32_active_relative_drift":max(relative),"native_fp32_sibling_max_abs":max(sibling),
        "bf16_all_vocab_disarmed":disarmed_max,"stock_generate_recoveries":recoveries,
        "effective_vocab":base.config.vocab_size,"hold_tokens":len(holds),"forward_seconds":time.perf_counter()-start}),flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.inference_mode():
        {"prepare_pin":prepare_pin,"verify_pin":verify_pin}[sys.argv[1]](Path(sys.argv[2]))

