"""Reference feature generation from already serialized Permission/API strings.

This is NOT a reconstruction of the exact historical embedding cache. The
historical model/tokenizer revisions are unverified; use the frozen arrays for
the reported evaluation. No APK extraction or model fine-tuning is performed.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from risk import corrected_risk

MODELS = {
    "permission": ("Qwen/Qwen2.5-1.5B-Instruct", "qwen15_perm", 1536),
    "api": ("meta-llama/Llama-3.2-1B-Instruct", "llama32_1b_api", 2048),
}


def normalize(x):
    x = np.clip(np.nan_to_num(x.astype(np.float32), nan=0., posinf=0., neginf=0.), -50., 50.)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return np.ascontiguousarray(x, dtype=np.float32)


def encode_view(texts, branch, revision, batch_size=4):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for the reference FP16 encoder")
    model_id, _, dim = MODELS[branch]
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tokenizer.padding_side = "right"
    tokenizer.truncation_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, torch_dtype=torch.float16, device_map="auto")
    model.eval()
    device = next(model.parameters()).device
    chunks = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            inputs = tokenizer(texts[start:start + batch_size], padding=True,
                               truncation=True, max_length=1024, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            output = model(**inputs, output_hidden_states=True,
                           return_dict=True, use_cache=False)
            hidden = output.hidden_states[-1].float()
            if branch == "permission":
                hidden = torch.nan_to_num(hidden, nan=0., posinf=0., neginf=0.)
            mask = inputs["attention_mask"].unsqueeze(-1).float().to(hidden.device)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            if branch == "permission":
                pooled = torch.nan_to_num(pooled, nan=0., posinf=0., neginf=0.)
            chunks.append(pooled.cpu().numpy().astype(np.float32))
            del inputs, output, hidden, mask, pooled
            if start % (batch_size * 50) == 0:
                print(branch, start, "/", len(texts), flush=True)
    result = normalize(np.vstack(chunks))
    if result.shape != (len(texts), dim):
        raise ValueError("Unexpected dimension")
    resolved = getattr(model.config, "_commit_hash", None)
    del model, tokenizer
    torch.cuda.empty_cache()
    return result, resolved


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--views", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--qwen-revision", required=True)
    p.add_argument("--llama-revision", required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError("Choose a new directory; do not overwrite frozen data")
    v = pd.read_csv(args.views, keep_default_na=False)
    if list(v.columns) != ["global_csv_index", "permission_text", "api_text"]:
        raise ValueError("Expected exactly global_csv_index,permission_text,api_text")
    if not len(v) or not np.array_equal(v.global_csv_index, np.arange(len(v))):
        raise ValueError("Input row indices must be sequential and zero-based")
    texts = {"permission": v.permission_text.astype(str).tolist(),
             "api": v.api_text.astype(str).tolist()}
    args.out.mkdir(parents=True)
    revisions = {"permission": args.qwen_revision, "api": args.llama_revision}
    meta = {"historical_cache_reproduction": False,
            "input_sha256": hashlib.sha256(args.views.read_bytes()).hexdigest(),
            "max_length": 1024, "batch_size": 4, "dtype": "float16",
            "models": {}}
    for branch, rev in revisions.items():
        a, resolved = encode_view(texts[branch], branch, rev)
        np.save(args.out / ("fresh_" + MODELS[branch][1] + ".npy"), a)
        meta["models"][branch] = {"model": MODELS[branch][0], "requested_revision": rev,
                                  "resolved_revision": resolved}
    np.save(args.out / "fresh_risk.npy", corrected_risk(texts["permission"], texts["api"]))
    (args.out / "generation.json").write_text(json.dumps(meta, indent=2))
    print("Fresh features generated; do not substitute them for the frozen reported arrays.")


if __name__ == "__main__":
    main()
