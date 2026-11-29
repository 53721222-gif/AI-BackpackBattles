"""Extra frozen-seed repeatability controls for a selected exam (evaluation only)."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed

from backpack_ai.provenance import atomic_json
from backpack_v2.stage2_evaluate import OUT,ROOT,read,hashes,measure,summarize


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--case',default='01-snake-scythe')
    parser.add_argument('--seeds',nargs='+',type=int,default=[29,43])
    args=parser.parse_args()
    case=next(c for c in read(ROOT/'output/backpack_v2/stage0/exam.json')['cases'] if c['id']==args.case)
    folder=OUT/'exam-repeats'
    jobs=[(case,'exam',seed,4,hashes(),str(folder)) for seed in args.seeds]
    rows=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for future in as_completed([pool.submit(measure,j) for j in jobs]):
            rows.append(future.result())
            print('COMPLETED REPEAT',len(rows),'/',len(jobs),flush=True)
    atomic_json(folder/'rows.json',rows)
    atomic_json(folder/'summary.json',summarize(rows))
