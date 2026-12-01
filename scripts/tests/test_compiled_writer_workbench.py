"""Deterministic local checks for the static writer's physical sign and SQL decision boundary."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import torch
from tokenizers import Tokenizer, models, decoders, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3_5ForCausalLM, Qwen3_5TextConfig
from mech_interp.workbench.placement.writer_capture import model_at
from mech_interp.workbench.placement.writer_fit import compile_slots, export, freeze, native
from mech_interp.workbench.placement.writer_mode import ModeReader


def tiny_tokenizer(path):
    literals = [" ABSTAIN]", " WRITE]"]
    words=[x.replace(" ", "Ġ") for x in literals]
    symbols=list(dict.fromkeys(["<unk>", "<eos>", "X", "Y", "Ċ", *"".join(words)]))
    merges=[]
    for literal in words:
        prefix=literal[0]
        for letter in literal[1:]:
            pair=(prefix,letter)
            prefix+=letter
            if pair not in merges:
                merges.append(pair)
                symbols.append(prefix)
    vocab={s:i for i,s in enumerate(dict.fromkeys(symbols))}
    bpe=Tokenizer(models.BPE(vocab=vocab,merges=merges,unk_token="<unk>"))
    bpe.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=False)
    bpe.decoder=decoders.ByteLevel()
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=bpe,unk_token="<unk>",eos_token="<eos>")
    tokenizer.save_pretrained(path)
    return tokenizer,literals


class CompiledWriterTest(unittest.TestCase):
    def test_freeze_refuses_changed_fit_choice(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            freeze(out,{"choice":4})
            freeze(out,{"choice":4})
            with self.assertRaisesRegex(ValueError,"alter"):
                freeze(out,{"choice":5})

    @unittest.skipUnless(os.environ.get("PORTIA_CLI"), "set PORTIA_CLI to a built Rust compiler/surgeon")
    @torch.inference_mode()
    def test_rust_static_slots_flip_both_completed_modes_on_reloaded_tiny_hf(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            ckpt=out/"models--Qwen--Qwen3.5-0.8B-Base"/"snapshots"/"tiny-fixture"
            ckpt.mkdir(parents=True)
            tokenizer,literals=tiny_tokenizer(ckpt)
            ids={s:tokenizer.encode(s,add_special_tokens=False)[0] for s in [*literals,"X","Y"]}
            for label in literals:
                self.assertEqual(tokenizer.decode([ids[label]]),label)
            cfg=Qwen3_5TextConfig(vocab_size=len(tokenizer),hidden_size=32,intermediate_size=48,num_hidden_layers=2,
                num_attention_heads=4,num_key_value_heads=2,head_dim=8,linear_num_key_heads=2,
                linear_num_value_heads=4,linear_key_head_dim=8,linear_value_head_dim=8,
                layer_types=["full_attention","full_attention"],tie_word_embeddings=True,dtype="bfloat16")
            model=Qwen3_5ForCausalLM(cfg).to(torch.bfloat16).eval()
            for par in model.parameters():
                par.zero_()
            emb=model.get_input_embeddings().weight
            for token,sign in (("X",1),("Y",-1)):
                emb[ids[token],0]=sign
                emb[ids[token],1]=-.001*sign
                emb[ids[token],2]=1.
            emb[ids[literals[0]],1]=1.
            emb[ids[literals[1]],1]=-1.
            model.save_pretrained(ckpt)
            args=SimpleNamespace(checkpoint=ckpt,out_dir=out,portia_cli=Path(os.environ["PORTIA_CLI"]))
            topology=native(args.portia_cli,["fingerprint","--model",ckpt,"--topology"],out/"fingerprint.log")
            decoder=ModeReader(tokenizer)
            def invoke(checkpoint):
                loaded=model_at(checkpoint)
                scores={}
                states={}
                def record(_,inputs,output):
                    states["x"]=output[0,-1].tolist()
                    states["norm"]=float(inputs[0][0,-1].norm())
                original={}
                for token in ("X","Y"):
                    with loaded.model.layers[1].post_attention_layernorm.register_forward_hook(record):
                        forward=loaded(input_ids=torch.tensor([[ids[token]]]),use_cache=True,logits_to_keep=1)
                    original[token]=dict(states)
                    logits=forward.logits[0,-1]
                    result=decoder.complete(loaded,forward.past_key_values,logits,literals+[l+"\n" for l in literals],False)
                    all_partitions=decoder.complete(loaded,forward.past_key_values,logits,literals+[l+"\n" for l in literals],True)
                    scores[token]=(result["mode"],float(logits[ids[literals[0]]]-logits[ids[literals[1]]]),all_partitions["mode"])
                return original,scores
            stock,s0=invoke(ckpt)
            target=torch.zeros(32)
            target[1]=1
            rules=[]
            for arm,opposite,sign in (("X","Y",1),("Y","X",-1)):
                rules.append(dict(obligation_id=arm,layer_idx=1,positive_activations=[stock[arm]["x"]],
                        negative_activations=[stock[opposite]["x"]],target_readout_vector=(target*sign).tolist(),
                        write_scale=.07,unnormalized_residual_norm=stock[arm]["norm"],require_exact_bf16_zero=True))
            manifest=compile_slots(args,"static",rules,{1:torch.zeros(32)},topology)
            edited=export(args,manifest)
            _,s1=invoke(edited)
            self.assertEqual((s0["X"][0],s0["Y"][0]),("WRITE","ABSTAIN"))
            self.assertEqual((s1["X"][0],s1["Y"][0]),("ABSTAIN","WRITE"))
            self.assertGreater(s1["X"][1],s0["X"][1])
            self.assertLess(s1["Y"][1],s0["Y"][1])
            self.assertEqual((s1["X"][2],s1["Y"][2]),("ABSTAIN","WRITE"))


if __name__=="__main__":
    unittest.main()
