#!/usr/bin/env python3
"""Calculate MetaModel physical, active-compute and conservative equivalent sizes."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from typing import Optional

from model import MetaModel, ModelConfig
from train import parse_int_tuple


def calculate(cfg: ModelConfig, weight_bytes: int = 2) -> dict:
    d = cfg.d_model
    h = cfg.moe_hidden
    n = cfg.n_layers
    e = cfg.n_experts
    k = cfg.top_k
    v = cfg.vocab_size
    executions = cfg.total_layer_executions
    routed_layer_executions = (
        0 if cfg.static_layers else cfg.num_routed_blocks * cfg.layers_per_routed_block
    )
    anchor_executions = 0 if cfg.static_layers else len(cfg.anchor_layers)

    attention = 4 * d * d
    layer_norms = 3 * d
    expert_full = 3 * d * h
    expert_storage = e * expert_full
    shared_ffn = expert_full
    moe_routers = (d + h) * e + 2 * e
    moe_router_weights = (d + h) * e
    layer_total = attention + layer_norms + expert_storage + shared_ffn + moe_routers
    layer_active_matrix = attention + k * expert_full + shared_ffn
    layer_active_all = layer_active_matrix + layer_norms + moe_routers

    inter_layer_router = (
        d * n + n + (n + 1) * d + (n + 1) * n
        + cfg.layers_per_routed_block * d
        + (cfg.num_routed_blocks * d if cfg.num_routed_blocks > 1 else 0)
    )
    router_compute_per_position = d * n + d + n
    router_positions = (
        0
        if cfg.static_layers
        else cfg.num_routed_blocks * cfg.layers_per_routed_block
    )
    embedding = v * d
    head_norm = d

    physical_decoder = n * layer_total + inter_layer_router
    physical_total = embedding + head_norm + physical_decoder
    physical_components = {
        "embedding_tied_head": embedding,
        "inter_layer_router": inter_layer_router,
        "attention": n * attention,
        "layer_norms": n * layer_norms,
        "moe_expert_storage": n * expert_storage,
        "shared_ffn": n * shared_ffn,
        "moe_routers": n * moe_routers,
        "head_norm": head_norm,
    }
    component_fractions = {
        name: value / physical_total for name, value in physical_components.items()
    }
    active_matrix = executions * layer_active_matrix
    active_with_head_matrix = active_matrix + embedding
    active_compute_all = (
        executions * layer_active_all
        + router_positions * router_compute_per_position
        + embedding
    )
    linear_multiply_adds = (
        executions * (layer_active_matrix + moe_router_weights)
        + router_positions * d * n
        + embedding
    )

    equivalent_experts = e * e
    equivalent_layer_total = (
        attention
        + layer_norms
        + equivalent_experts * expert_full
        + shared_ffn
        + moe_routers
    )
    equivalent_decoder = n * equivalent_layer_total + inter_layer_router
    equivalent_total = embedding + head_norm + equivalent_decoder

    if cfg.static_layers:
        layer_path_upper_bound = 1
    else:
        layer_path_upper_bound = (
            math.factorial(cfg.layers_per_routed_block) ** cfg.num_routed_blocks
        )

    return {
        "config": asdict(cfg),
        "physical": {
            "total": physical_total,
            "decoder": physical_decoder,
            "embedding_tied_head": embedding,
            "inter_layer_router": inter_layer_router,
            "attention": n * attention,
            "layer_norms": n * layer_norms,
            "moe_expert_storage": n * expert_storage,
            "shared_ffn": n * shared_ffn,
            "moe_routers": n * moe_routers,
            "head_norm": head_norm,
            "component_fractions": component_fractions,
            "weight_memory_bytes": physical_total * weight_bytes,
        },
        "active_compute_per_token": {
            "layer_executions": executions,
            "routed_layer_executions": routed_layer_executions,
            "routed_blocks": 0 if cfg.static_layers else cfg.num_routed_blocks,
            "router_positions": router_positions,
            "anchor_executions": anchor_executions,
            "matrix_decoder_only": active_matrix,
            "matrix_with_tied_head": active_with_head_matrix,
            "all_linear_and_small_ops": active_compute_all,
            "linear_multiply_adds": linear_multiply_adds,
            "approx_linear_flops": 2 * linear_multiply_adds,
        },
        "conservative_equivalent": {
            "moa_equivalent_experts_per_layer": equivalent_experts,
            "moa_active_pair_paths_per_token": k * k,
            "moa_total_pair_paths": e * e,
            "moa_capacity_multiplier_vs_physical_experts": e,
            "total": equivalent_total,
            "decoder": equivalent_decoder,
            "total_over_physical": equivalent_total / physical_total,
            "layer_path_upper_bound": layer_path_upper_bound,
            "notes": [
                "MoA equivalent capacity uses the project's E^2 up/down expert-pair convention.",
                "The equivalent total counts each physical layer once; it does not multiply parameters by the MoL path bound.",
                "The MoL path bound is (N!)^R for learned permutations of each routed block, not a parameter multiplier.",
                "Active compute counts the executed top-k up/down matrices, shared FFN, attention, routers and tied output head.",
                "The current forward stores head_norm but does not apply it, so it is physical-only in this accounting.",
            ],
        },
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vocab-size", type=int, default=64000)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--n-layers", type=int, default=10)
    p.add_argument("--n-experts", type=int, default=8)
    p.add_argument("--top-k", type=int, default=2)
    p.add_argument("--moe-ratio", type=int, default=2)
    p.add_argument("--layer-hops", type=int, default=20)
    p.add_argument("--num-routed-blocks", type=int, default=1)
    p.add_argument("--no-auto-anchor", action="store_true")
    p.add_argument("--anchor-layers", type=str, default="")
    p.add_argument("--anchor-after-hops", type=str, default="")
    p.add_argument("--static", action="store_true")
    p.add_argument(
        "--weight-bytes",
        type=int,
        choices=(2, 4),
        default=2,
        help="bytes per stored weight; excludes optimizer states and activations",
    )
    p.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p.add_argument(
        "--verify-model",
        action="store_true",
        help="instantiate MetaModel and verify the physical parameter formula",
    )
    return p


def format_number(value: int) -> str:
    return f"{value:,}"


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = ModelConfig(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        n_experts=args.n_experts,
        top_k=args.top_k,
        moe_ratio=args.moe_ratio,
        layer_hops=args.layer_hops,
        auto_anchor_layers=not args.no_auto_anchor,
        num_routed_blocks=args.num_routed_blocks,
        anchor_layers=parse_int_tuple(args.anchor_layers),
        anchor_after_hops=parse_int_tuple(args.anchor_after_hops) or None,
        static_layers=args.static,
    )
    result = calculate(cfg, args.weight_bytes)
    if args.verify_model:
        model = MetaModel(cfg)
        actual = model.num_parameters()
        expected = result["physical"]["total"]
        if actual != expected:
            raise SystemExit(
                f"physical parameter mismatch: formula={expected:,}, model={actual:,}"
            )
        result["physical"]["model_verified"] = True

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    physical = result["physical"]
    active = result["active_compute_per_token"]
    equivalent = result["conservative_equivalent"]
    print("MetaModel parameter calculator")
    print(
        f"config: D={cfg.d_model}, H={cfg.n_heads}, N={cfg.n_layers}, "
        f"E={cfg.n_experts}, K={cfg.top_k}, expert_hidden={cfg.moe_hidden}, "
        f"vocab={cfg.vocab_size}"
    )
    print(
        f"execution: routed_blocks={active['routed_blocks']}, "
        f"router_positions={active['router_positions']}, "
        f"routed_layer_executions={active['routed_layer_executions']}, "
        f"anchors={list(cfg.anchor_layers)}, total={cfg.total_layer_executions}"
    )
    print("\nPhysical parameters")
    print(f"  total                 {format_number(physical['total'])}")
    print(f"  decoder               {format_number(physical['decoder'])}")
    print(f"  tied embedding/head   {format_number(physical['embedding_tied_head'])}")
    print(f"  inter-layer router    {format_number(physical['inter_layer_router'])}")
    print("  component shares")
    component_labels = (
        ("embedding_tied_head", "tied embedding/head"),
        ("inter_layer_router", "inter-layer router"),
        ("attention", "attention"),
        ("layer_norms", "layer norms"),
        ("moe_expert_storage", "MoA expert storage"),
        ("shared_ffn", "shared FFN"),
        ("moe_routers", "MoA routers"),
        ("head_norm", "head norm"),
    )
    for key, label in component_labels:
        print(
            f"    {label:<20} {format_number(physical[key]):>14} "
            f"{physical['component_fractions'][key] * 100:6.2f}%"
        )
    print(f"  weight memory         {physical['weight_memory_bytes'] / 2**30:.2f} GiB")
    print("\nActive compute parameters per token")
    print(f"  decoder matrix        {format_number(active['matrix_decoder_only'])}")
    print(f"  with tied head        {format_number(active['matrix_with_tied_head'])}")
    print(
        f"  all linear/small ops  {format_number(active['all_linear_and_small_ops'])}"
    )
    print(f"  approx. linear FLOPs  {format_number(active['approx_linear_flops'])}")
    print("\nConservative equivalent capacity")
    print(
        f"  MoA expert pairs      {format_number(equivalent['moa_equivalent_experts_per_layer'])} per layer"
    )
    print(f"  equivalent total      {format_number(equivalent['total'])}")
    print(f"  equivalent / physical {equivalent['total_over_physical']:.3f}x")
    print(
        f"  MoL path upper bound  {format_number(equivalent['layer_path_upper_bound'])}"
    )
    print(
        "  note: E^2 counts up/down expert pairs; the MoL path bound is not a parameter multiplier."
    )
    if args.verify_model:
        print("  model verification     passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
