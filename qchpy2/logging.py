try:
    from tqdm.notebook import tqdm
except ImportError:
    from tqdm import tqdm
    
from collections.abc import Callable
from contextlib import contextmanager

def make_ao_integral_callback(target_updates: int = 100) -> tuple[Callable[[str, int, int], None], dict[str, tqdm]]:
    bars: dict[str, tqdm] = {}

    def eri_callback(name: str, current: int, total: int) -> None:
        bar = bars.get(name)

        if bar is None:
            label = {
                "core": "Building core Hamiltonian",
                "overlap": "Building overlap matrix",
                "schwarz": "Schwarz screening",
                "eri": "Building ERI tensor",
            }[name]
            bar = bars[name] = tqdm(total=total, desc=label, mininterval=0)

        report_every = max(1, total // target_updates)
        is_final_update = current == total
        has_advanced_enough = current - bar.n >= report_every

        if is_final_update or has_advanced_enough:
            bar.update(current - bar.n)

            if is_final_update:
                bar.refresh()

    return eri_callback, bars

@contextmanager
def ao_integral_progress(target_updates: int = 100):
    callback, bars = make_ao_integral_callback(target_updates)

    try:
        yield callback
    finally:
        for bar in bars.values():
            bar.close()

