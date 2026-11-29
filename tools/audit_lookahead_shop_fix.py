"""Re-run the accepted original probes, redirecting every output to Step3.2b."""
import inspect
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    import tools.check_live_shop_original as original
    import tools.audit_live_shop as hooks
    out=ROOT/'output/backpack_v2/stage3_2b'
    for name in ('scene-fix-original','scene-fix-hooks'):
        if (out/name).exists():raise FileExistsError('Refusing to overwrite an audit')
    original.OUT=out/'scene-fix-original';original.main()
    text=inspect.getsource(hooks.main)
    before="out=ROOT/'output/backpack_v2/stage3_1_alignment'"
    after="out=ROOT/'output/backpack_v2/stage3_2b/scene-fix-hooks'"
    if text.count(before)!=1:raise ValueError('Original audit output routing changed')
    exec(compile(text.replace(before,after),hooks.__file__,'exec'),hooks.__dict__)
    sys.argv=['audit_lookahead_shop_fix','--extended'];hooks.main()


if __name__=='__main__':main()
