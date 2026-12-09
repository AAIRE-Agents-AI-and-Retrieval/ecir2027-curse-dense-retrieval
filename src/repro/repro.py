import click

from repro.cli.bm25 import bm25
from repro.cli.dense import dense
from repro.cli.energy_bench import energy_bench
from repro.cli.index_sizes import index_sizes_command
from repro.cli.pool import pool
from repro.cli.random_noise import random_noise
from repro.cli.significance import significance
from repro.cli.splade import splade
from repro.cli.table import table
from repro.random_noise import register_all


@click.group()
def main():
    """
    Reproducibility experiments for large index sizes.
    """
    # So any dataset a previous `repro random-noise` run materialized is loadable by id (e.g. by bm25/dense)
    # without those commands knowing random-noise exists -- see repro.random_noise.register_all.
    register_all()


main.add_command(bm25)
main.add_command(dense)
main.add_command(energy_bench)
main.add_command(index_sizes_command)
main.add_command(pool)
main.add_command(random_noise)
main.add_command(significance)
main.add_command(splade)
main.add_command(table)
