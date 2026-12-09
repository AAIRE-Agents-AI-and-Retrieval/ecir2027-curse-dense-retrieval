from typing import Optional, Tuple

import click

from repro.config import POOL_DEPTHS, POOL_RRF_K, POOL_SYSTEMS, PREDEFINED_CORPORA
from repro.pooling import build_pool, default_pool_name, write_pool


@click.command()
@click.argument("irds_dataset", type=str)
@click.option("--system", "systems", multiple=True,
              help=f"A run to fuse, by run name (repeatable): a script name like bm25, or dense-<model>. "
                   f"[default: {' '.join(POOL_SYSTEMS)}]")
@click.option("--depth", type=int, default=None,
              help="Pool depth: distractors come from each query's fused top-DEPTH. [default: POOL_DEPTHS in "
                   "repro/config.py]")
@click.option("--rrf-k", type=int, default=POOL_RRF_K, show_default=True, help="The Reciprocal Rank Fusion constant.")
@click.option("--name", default=None,
              help="The pool's name, as used by --pool. [default: rrf-<sorted systems>, plus -k<depth> / -rrfk<k> "
                   "if those differ from the defaults]")
@click.option("--leave-one-out", is_flag=True, default=False,
              help="Also build one pool per system, from all the other systems -- for the leave-one-out pool bias "
                   "ablation (see README.md, \"Pooling bias\").")
@click.option("--overwrite", is_flag=True, default=False,
              help="Replace an existing pool of the same name even if its distractors differ.")
def pool(irds_dataset: str, systems: Tuple[str, ...], depth: Optional[int], rrf_k: int, name: Optional[str],
         leave_one_out: bool, overwrite: bool):
    """
    Build a distractor pool for pooled corpus subsampling from the full-corpus runs of several systems.

    The runs are fused with Reciprocal Rank Fusion; every document in a query's fused top-DEPTH that isn't
    judged relevant to it (judged non-relevant or unjudged) becomes a distractor. Use the result with
    `--corpus-subsampling pooled --pool <name>` on bm25, splade and dense.
    """
    if irds_dataset in PREDEFINED_CORPORA:
        raise click.UsageError(f"{irds_dataset} ships its own corpora, core corpus included (see README.md, \"CoRE "
                               f"dataset\") -- it can't be pooled.")
    systems = sorted(set(systems or POOL_SYSTEMS))
    if depth is None:
        if irds_dataset not in POOL_DEPTHS:
            raise click.UsageError(f"No pool depth configured for {irds_dataset} in POOL_DEPTHS (repro/config.py); "
                                   f"add one there or pass --depth.")
        depth = POOL_DEPTHS[irds_dataset]
    if leave_one_out and len(systems) < 2:
        raise click.UsageError("--leave-one-out needs at least two systems.")

    pool_name = name or default_pool_name(irds_dataset, systems, depth, rrf_k)
    pools = [(pool_name, systems)]
    if leave_one_out:
        for left_out in systems:
            remaining = [system for system in systems if system != left_out]
            loo_name = f"{name}-without-{left_out}" if name else default_pool_name(irds_dataset, remaining, depth, rrf_k)
            pools.append((loo_name, remaining))

    leave_one_out_pools = {left_out: loo_name for (loo_name, _), left_out in zip(pools[1:], systems)}
    for current_name, current_systems in pools:
        click.echo(f"Building pool {current_name}...")
        manifest, distractors, fused_top = build_pool(irds_dataset, current_systems, depth, rrf_k)
        if current_name == pool_name and leave_one_out_pools:
            manifest["leave_one_out_pools"] = leave_one_out_pools
        write_pool(irds_dataset, current_name, manifest, distractors, fused_top, overwrite=overwrite)

    click.echo(f"Done. Evaluate on it with: --corpus-subsampling pooled --pool {pool_name}")
