import argparse
import hashlib
import json
import pickle
import random
import statistics
import sys
import time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent/'src'
sys.path.insert(0,str(SRC))
from datasets import CharadesSTA
from models import PCNet
from pcnetpp import _components, _windows, cal_nll_loss, move_to_device

MODES = {'Base':(0,1,False),
         'CF-anchor':(6,3,False), 'CBC-only':(0,1,True), 'CPR':(6,3,True)}


def forward(model, batch, config, mode):
    lam, power, cbc = MODES[mode]
    model.use_counterfactual_utility = bool(lam)
    model.counterfactual_deletion_power = power
    out = model(epoch=0,positive_only=True,**batch)
    k = model.num_props
    if lam:
        inside, deleted = _components(out,k)
        score = inside-lam*deleted
    else:
        assert out['counterfactual_deletion_words_logit'] is None
        targets = [out[key].repeat_interleave(k,0) for key in ['words_id','words_mask']]
        inside,_ = cal_nll_loss(out['words_logit'],*targets)
        score = inside.view(-1,k)
    if cbc:
        return _windows(out,score,config)[0][:,0]
    c,w = (out[key].reshape_as(score) for key in ['center','width'])
    windows = torch.stack([c-w/2,c+w/2],-1).clamp(0,1)
    return windows.gather(1,score.argsort(1)[:,:1,None].expand(-1,1,2))[:,0]


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--checkpoint',type=Path,required=True)
    cli.add_argument('--feature',type=Path)
    cli.add_argument('--output',type=Path,default=Path('measured.json'))
    args = cli.parse_args()
    device = torch.device('cpu' if args.smoke else 'cuda')
    if not args.smoke and not torch.cuda.is_available():
        raise RuntimeError('CUDA required for timing')
    cfg = json.loads((SRC.parent/'configs/charades.json').read_text())
    data = cfg['dataset']
    repo = ROOT.parent
    feature = args.feature or repo/data['feature_path']
    data['feature_path'] = str(feature)
    with (repo/data['vocab_path']).open('rb') as f:
        ds = CharadesSTA(repo/data['test_data'],pickle.load(f),data,split='test')
    ck = args.checkpoint
    checksum = hashlib.sha256(ck.read_bytes()).hexdigest()
    if not args.smoke and torch.cuda.mem_get_info()[0] < 3*1024**3:
        raise RuntimeError('Insufficient GPU headroom for pilot')
    model = PCNet(dict(cfg['model']['config'],vocab_size=ds.vocab_size,
                       max_epoch=cfg['train']['max_num_epochs']))
    model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['model_parameters'])
    model.eval().to(device)
    rng = random.Random(20261217)
    warm, blocks, repeats = (0,1,1) if args.smoke else (30,5,97)
    loader = iter(torch.utils.data.DataLoader(ds,batch_size=32,collate_fn=ds.collate_data))
    features = [next(loader)['net_input'] for _ in range(repeats)]
    if not args.smoke:
        assert len(ds)==3096 and sum(b["words_feat"].size(0) for b in features)==3096
    samples = []
    for j in range(-warm,blocks*repeats):
        batch = move_to_device(features[j % repeats],device)
        order = list(MODES)
        rng.shuffle(order)
        row = {}
        for mode in order:
            inputs = dict(batch, words_feat=batch['words_feat'].clone())
            if not args.smoke:
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
            pred = forward(model,inputs,cfg['cpr'],mode)
            if not args.smoke:
                torch.cuda.synchronize()
                row[mode] = (time.perf_counter_ns()-start)/1e6
            assert pred.shape==(inputs["words_feat"].size(0),2) and torch.isfinite(pred).all()
        if j>=0:
            samples.append(row)
    if args.smoke:
        print('CPU smoke passed',list(MODES))
        return
    for row in samples:
        row['CPR_minus_anchor'] = row['CPR']-row['CF-anchor']
    summary = {}
    for key in samples[0]:
        means = [sum(r[key] for r in samples[i:i+repeats])/len(ds)
                 for i in range(0,len(samples),repeats)]
        summary[key] = dict(blocks=means,mean=statistics.mean(means),sd=statistics.stdev(means))
    result = dict(peak_mib=torch.cuda.max_memory_allocated()/2**20,protocol='5 full TT passes shuffled mode order per batch, total batch ms divided by 3096',batch=32,torch=torch.__version__,cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(),warmup=warm,repeats=repeats,
                  feature=str(feature),sha256=checksum,ms_per_query=summary,raw=samples)
    print(summary)
    args.output.write_text(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
