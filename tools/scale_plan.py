"""Plan Qwen2.5 Base sizes from metadata. Never reads or downloads weights."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class Model:
    revision: str
    layers: int
    hidden: int
    intermediate: int
    kv_heads: int
    eps: float
    shards: int
    bf16_bytes: int


# Qwen/Qwen2.5-{size}B at the revisions below. Fields come from config.json
# and model.safetensors.index.json. All use head_dim 128 and untied embeddings.
MODELS = {
    7: Model("d149729398750b98c0af14eb82c78cfe92750796", 28, 3584, 18944, 4, 1e-6, 4, 15_231_233_024),
    14: Model("97e1e76335b7017d8f67c08a19d103c0504298c9", 48, 5120, 13824, 8, 1e-5, 8, 29_540_067_328),
    32: Model("1818d35814b8319459f4bd55ed1ac8709630f003", 64, 5120, 27648, 8, 1e-5, 17, 65_527_752_704),
    72: Model("efba10c8e54e91e0d9570ab5f7b51a958474d4cb", 80, 8192, 29568, 8, 1e-5, 37, 145_412_407_296),
}
VOCAB = 152_064
TOKENIZER_BYTES = 7_031_645
BLOCK = 64


def config_fields(model):
    return dict(model_type="qwen2", hidden_size=model.hidden,
                intermediate_size=model.intermediate, num_hidden_layers=model.layers,
                num_attention_heads=model.hidden // 128, num_key_value_heads=model.kv_heads,
                vocab_size=VOCAB, tie_word_embeddings=False, torch_dtype="bfloat16",
                rope_theta=1_000_000, rms_norm_eps=model.eps, use_sliding_window=False)


def check_metadata(size, config, index):
    """Check selected fields and shard coverage only. No checksum or weight validation."""
    model = MODELS[size]
    for key, value in config_fields(model).items():
        if config.get(key) != value:
            raise ValueError(f"{size}B config mismatch: {key}")
    if index["metadata"]["total_size"] != model.bf16_bytes:
        raise ValueError(f"{size}B BF16 size mismatch")
    names = {"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}
    for i in range(model.layers):
        prefix = f"model.layers.{i}."
        for proj in ("q", "k", "v", "o"):
            names.add(prefix + f"self_attn.{proj}_proj.weight")
            if proj != "o":
                names.add(prefix + f"self_attn.{proj}_proj.bias")
        for proj in ("gate", "up", "down"):
            names.add(prefix + f"mlp.{proj}_proj.weight")
        names.update(prefix + norm + ".weight" for norm in ("input_layernorm", "post_attention_layernorm"))
    shards = {f"model-{i:05d}-of-{model.shards:05d}.safetensors" for i in range(1, model.shards + 1)}
    if set(index["weight_map"]) != names or set(index["weight_map"].values()) != shards:
        raise ValueError(f"{size}B tensor names or shard list mismatch")


def plan(size):
    model = MODELS[size]
    d, f, kv = model.hidden, model.intermediate, 128 * model.kv_heads
    projections = [(d, d), (kv, d), (kv, d), (d, d), (f, d), (f, d), (d, f)] * model.layers
    matrices = projections + [(VOCAB, d)] * 2
    if any(n % BLOCK for _, n in matrices):
        raise ValueError("Incomplete quantization block")
    weights = sum(m * n for m, n in matrices)
    vectors = d + model.layers * (3 * d + 2 * kv)  # norms and Q/K/V biases
    parameters = weights + vectors
    if 2 * parameters != model.bf16_bytes:
        raise ValueError("Geometry disagrees with safetensors payload")
    blocks = weights // BLOCK
    # Current A uses floor on cumulative boundaries. Report the discrepancy
    # separately from the estimate at exactly four raw bits per weight.
    cuts = [blocks * p // 100 for p in (0, 50, 80, 95, 100)]
    raw = sum((b - a) * width * 8 for a, b, width in zip(cuts[:-1], cuts[1:], (3, 4, 6, 8)))
    parts = dict(
        q=weights // 2, s=blocks, vectors=2 * vectors, _tokenizer=TOKENIZER_BYTES,
        tags=sum(m * ((n // BLOCK + 3) // 4) for m, n in matrices),
        offsets=sum(4 * (m + 1) for m, _ in matrices),
        lut=len(matrices) * 4 * 256 * 4,
        gain=sum(2 * n for _, n in matrices),
        perm=sum(2 * n for _, n in projections),
        left=sum(8 * m for m, _ in projections),
        right=sum(8 * n for _, n in projections),
    )
    # Only the index, trailer and alignment are extrapolated from 7B A.
    overhead = round(156_078 * len(matrices) / 198)
    estimate = sum(parts.values()) + overhead
    return dict(model=f"Qwen/Qwen2.5-{size}B", revision=model.revision,
                supported_by_v6=size == 7, shards=model.shards, parameters=parameters,
                config=config_fields(model),
                matrices=len(matrices), blocks=blocks, bf16_bytes=model.bf16_bytes,
                category_bytes=parts, estimated_padding_and_index=overhead,
                estimated_v6_bytes=estimate, estimated_bpw=8 * estimate / parameters,
                kv_fp32_bytes_at_1024=2 * model.layers * kv * 1024 * 4,
                partial_tag_rows=sum(m for m, n in matrices if (n // BLOCK) % 4),
                policy_a_rounding_extra_bytes=raw - parts["q"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=MODELS)
    parser.add_argument("--metadata", type=Path, help="Local config + safetensors index for --size")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.metadata:
        if not args.size:
            parser.error("--metadata requires --size")
        try:
            config = json.loads((args.metadata / "config.json").read_bytes())
            index = json.loads((args.metadata / "model.safetensors.index.json").read_bytes())
            check_metadata(args.size, config, index)
        except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
            parser.error(str(error))
    plans = [plan(size) for size in ([args.size] if args.size else MODELS)]
    if args.json:
        print(json.dumps(plans, indent=2))
        return
    print("Qwen2.5 Base | BF16 GB | v6 est. GB | est. bpw | KV MiB (1024) | v6 runtime")
    for p in plans:
        status = "supported" if p["supported_by_v6"] else "port required"
        print(f"{p['model'].split('-')[-1]:>12} | {p['bf16_bytes']/1e9:7.2f} | "
              f"{p['estimated_v6_bytes']/1e9:10.2f} | {p['estimated_bpw']:8.3f} | "
              f"{p['kv_fp32_bytes_at_1024']//2**20:13} | {status}")
        if p["partial_tag_rows"] or p["policy_a_rounding_extra_bytes"]:
            print(f"  Rows with partial tag: {p['partial_tag_rows']}, "
                  f"A quota rounding: {p['policy_a_rounding_extra_bytes']:+d} bytes")
    print("File size estimates only. No inference, RAM peak or quality measured.")


if __name__ == "__main__":
    main()
