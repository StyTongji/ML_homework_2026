"""Frozen router vs adaptive solver controller. No test-time oracle or tuning on test labels."""
import json,zipfile
import numpy as np
import torch

from tutor.metrics import norm, paired_ci, template
from tutor.prepare import DATA, raw
from tutor.records import read, write
from experiments.common import SEEDS, sample
from experiments.v6.config import DOC, OUT
from experiments.v6.episodes import SolverEpisode, dataset
from experiments.v6.train import BASE, VARIANTS, config, episode, greedy, load_net

COST=BASE['cost']
GRID=np.round(np.arange(0,1.001,.05),2)
TUNING=('main','large_pool','low_lr','ema','stable','stable_low')

def select_controller(dev):
    table=[]
    for name in TUNING:
        obs=[];drift=[]
        for k in SEEDS:
            e=episode(dev,k,config(name))
            net=load_net(name,k,e)
            pred,tok,_,_=e.apply(greedy(net,e))
            obs.append((100*(pred==dev['gold']).mean(),100*(tok>0).mean(),tok.mean()))
            curve=read(OUT/f'{name}_{k}_curve.csv')
            drift.append(np.std([float(r['call_pct']) for r in curve[-5:]]))
        acc,calls,tokens=np.array(obs).T
        table.append(dict(name=name,dev_acc=acc.mean(),dev_call_pct=calls.mean(),
                        dev_call_sd=calls.std(ddof=1),dev_tokens=tokens.mean(),
                        dev_utility=(acc-100*COST*tokens/512).mean(),late_train_call_sd=np.mean(drift)))
    write(DOC/'stability.csv',table)
    return max(table,key=lambda x:(x['dev_utility'],-x['dev_tokens']))['name']

def choose(env,ask,cap=1536):
    a=env.data
    used=ask*np.minimum(a['lengths'],cap)
    return (np.where(ask,a['q'+str(cap)],env.cheap),used,ask&(used>512),ask)

def tune_threshold(a):
    """Calibrated confidence threshold tuned for utility on dev only."""
    envs=[SolverEpisode(a,k) for k in SEEDS]
    stats=[]
    for th in GRID:
        scores=[]
        for env in envs:
            pred,tok,*_=choose(env,~env.has|(env.rel<th))
            scores.append(100*((pred==a['gold']).mean()-COST*tok.mean()/512))
        stats.append(dict(threshold=round(float(th),2),dev_utility=np.mean(scores)))
    write(DOC/'threshold_grid.csv',stats)
    return max(stats,key=lambda r:r['dev_utility'])['threshold']

def ridge(env):
    """Supervised fixed-budget alternative using the same pre-query state as DQN."""
    a=env.data
    x=np.column_stack((np.ones(env.n),env.observations[:,0]))
    y=(a['q1536']==a['gold'])*1.-(env.cheap==a['gold'])*1.-COST*a['lengths']/512
    reg=5*np.eye(x.shape[1]);reg[0,0]=0
    return np.linalg.solve(x.T@x+reg,x.T@y)

def describe(env,result):
    a=env.data
    pred,tok,more,use=result
    ok=pred==a['gold']
    called=tok>0
    replaced=use&env.has&(pred!=env.cheap)
    correct=env.cheap==a['gold']
    pct=lambda x:100*x.mean()
    assert np.all(tok<=a['lengths']) and np.all(tok>=0)
    m=dict(acc=pct(ok),correct=ok.sum(),coverage=pct(pred!=0),calls=called.sum(),call_pct=pct(called),
           mean_tokens=tok.mean(),utility=100*(ok.mean()-COST*tok.mean()/512),
           past512=more.sum(),changed=replaced.sum(),rescued=(replaced&ok).sum(),
           spoiled=(replaced&correct).sum(),blank_solved=(~env.has&ok).sum())
    return m,ok.astype(float),tok

def methods(a,train,k,threshold,split,mask_log,chosen):
    env=SolverEpisode(a,k)
    orig=SolverEpisode(a,k,original=True)
    rule=SolverEpisode(a,'R')
    oldrule=SolverEpisode(a,'R',original=True)
    def baseline(e,ask,cap=1536):
        return e,choose(e,ask,cap)
    allq=np.ones(env.n,bool)
    none=~allq
    for cap in (512,768,1536):
        yield 'qwen_'+str(cap),baseline(env,allq,cap)
        yield 'v3_fallback_'+str(cap),baseline(orig,~orig.has,cap)
        yield 'round_fallback_'+str(cap),baseline(env,~env.has,cap)
    yield 'rule_v3',baseline(oldrule,none)
    yield 'rule_v3_fallback',baseline(oldrule,~oldrule.has)
    yield 'rule_round_fallback',baseline(rule,~rule.has)
    yield 'v3',baseline(orig,none)
    yield 'round',baseline(env,none)
    yield 'score_rule',baseline(env,~env.has|(env.f[:,0]<.5))
    yield 'confidence',baseline(env,~env.has|(env.rel<threshold))
    yield 'rule_confidence',baseline(rule,~rule.has|(rule.rel<threshold))
    w=ridge(SolverEpisode(train,k))
    yield 'ridge',baseline(env,~env.has|(np.column_stack((np.ones(env.n),env.observations[:,0]))@w>0))
    for variant in VARIANTS:
        e=episode(a,k,config(variant))
        net=load_net(variant,k,e)
        actions=greedy(net,e)
        result=e.apply(actions)
        # Count the choices that would have been illegal before masking, on visited states.
        with torch.no_grad():
            pref=net(torch.from_numpy(e.observations)).argmax(-1).numpy()
        visit=np.column_stack((np.ones(e.n,bool),result[1]>0,result[2]))
        invalid=~np.take_along_axis(e.valid,pref[...,None],axis=-1)[...,0]
        after=~np.take_along_axis(e.valid,actions[...,None],axis=-1)[...,0]
        mask_log.append(dict(split=split,name=variant,seed=k,decisions=visit.sum(),
                             pre_mask=(invalid&visit).sum(),executed=(after&visit).sum()))
        yield variant,(e,result)
        if variant==chosen:
            yield 'selected',(e,result)
            yield 'fixed_outer',(rule,rule.apply(greedy(net,rule)))
            # Match this controller's call count without using any outcome to select the questions.
            n=int((result[1]>0).sum())
            assert n>=(~env.has).sum()
            rng=np.random.default_rng(k)
            rank=np.lexsort((rng.random(env.n),env.rel))
            ask=np.zeros(env.n,bool)
            ask[rank[:n]]=True
            assert np.all(ask|env.has)
            yield 'matched_confidence',baseline(env,ask)
            ask=~env.has
            ask[rng.choice(np.flatnonzero(env.has),size=n-ask.sum(),replace=False)]=True
            yield 'matched_random',baseline(env,ask)

def lock_dev(dev):
    threshold=tune_threshold(dev)
    chosen=select_controller(dev)
    print('dev threshold',threshold,'controller',chosen)
    (DOC/'selected.json').write_text(json.dumps(dict(model=chosen,threshold=threshold,
                objective_cost=COST),indent=2)+'\n')
    return threshold,chosen

def main():
    torch.set_num_threads(1)
    train=dataset('train')
    dev=dataset('dev')
    threshold,chosen=lock_dev(dev)
    bank,router,dev_src,test_src=raw()
    known=set(map(template,bank))
    all_known=known|set(map(template,router))|set(map(template,dev_src))
    with zipfile.ZipFile(DATA) as z:
        challenge=set(map(norm,json.loads(z.read('challenge_test.json'))))
    pilot=set(sample())
    summary=[];details=[];contrasts=[];slices=[];outer=[];difficult=[];mask_log=[]
    for split,a,src in [('dev',dev,dev_src),('test',dataset('test'),test_src)]:
        ids=a['ids']
        keys=[template(src[i]) for i in ids]
        clusters=np.unique(keys,return_inverse=True)[1]
        assert all(src[i]['correct']==' abcde'[g] for i,g in zip(ids,a['gold']))
        seen=np.array([x in known for x in keys])
        groups=dict(seen=seen,unseen=~seen,with_trial=a['need'],no_trial=~a['need'])
        if split=='test':
            groups['challenge']=np.array([norm(src[i]) in challenge for i in ids])
            groups['pilot']=np.array([i in pilot for i in ids])
            groups['outside_pilot']=~groups['pilot']
            groups['novel']=np.array([key not in all_known for key in keys])
        for level in range(3):groups[f'difficulty_{level}']=a['diff']==level
        for level in range(6):groups[f'topic_{level}']=a['topic']==level
        flags={};tokens={};stats={};audit={}
        for k in SEEDS:
            for name,(env,result) in methods(a,train,k,threshold,split,mask_log,chosen):
                m,ok,tok=describe(env,result)
                flags.setdefault(name,[]).append(ok)
                tokens.setdefault(name,[]).append(tok)
                stats.setdefault(name,[]).append(m)
                details.append(dict(split=split,name=name,seed=k,**m))
                if name=='selected':
                    audit[k]=dict(pred=result[0],used=result[1],more=result[2],choose=result[3],
                                  cheap=env.cheap,confidence=env.rel)
            outer.append(dict(split=split,seed=k,method='masked_dueling',
                diagnosis=100*a['diagnosed_'+str(k)][a['need']].mean(),
                friendly=a['friendly_'+str(k)].mean(),
                mismatch=a['invalid_'+str(k)].sum(),route_disagreement=(a['route_'+str(k)]!=a['route_R']).sum(),
                old_prediction_disagreement=(SolverEpisode(a,k,original=True).cheap!=SolverEpisode(a,'R',original=True).cheap).sum()))
        write(OUT/f'{split}_decisions.csv',[dict(id=i,seed=k,gold=int(a['gold'][j]),
              **{key:v[j] for key,v in values.items()}) for k,values in audit.items() for j,i in enumerate(ids)])
        for name,ms in stats.items():
            flags[name]=np.stack(flags[name])
            tokens[name]=np.stack(tokens[name])
            row=dict(split=split,name=name,n=len(ids),**{key:np.mean([m[key] for m in ms]) for key in ms[0]},
                     sd=100*flags[name].mean(1).std(ddof=1))
            summary.append(row)
            if name in ('main','selected','v3_fallback_1536','qwen_1536','confidence','matched_confidence','round',
                        'round_fallback_1536','fixed_outer','no_cost','cost40','ridge'):
                print(split,name,'acc / calls / tokens',*[round(row[key],3) for key in ['acc','calls','mean_tokens']])
                for group,ix in groups.items():
                    if not ix.any():continue
                    slices.append(dict(split=split,name=name,group=group,n=ix.sum(),
                        acc=100*flags[name][:,ix].mean(),mean_tokens=tokens[name][:,ix].mean(),
                        call_pct=100*(tokens[name][:,ix]>0).mean()))
        comparisons=[('selected',b) for b in ['v3_fallback_1536','qwen_1536','round_fallback_1536','fixed_outer',
            'matched_confidence','matched_random','confidence','score_rule','ridge','main']]
        comparisons+=[('main',b) for b in list(VARIANTS)[1:]]
        comparisons+=[('round','v3'),('v3_fallback_1536','rule_v3_fallback'),('qwen_1536','qwen_768'),
                      ('qwen_768','qwen_512'),('confidence','v3_fallback_1536'),('confidence','qwen_1536')]
        for name,b in comparisons:
            diff=flags[name]-flags[b]
            lo,hi=paired_ci(diff.mean(0),clusters)
            contrasts.append(dict(split=split,method=name,ref=b,pp=100*diff.mean(),lo=lo,hi=hi,
                                  wins=(diff>0).sum(1).mean(),losses=(diff<0).sum(1).mean(),
                                  delta_tokens=(tokens[name]-tokens[b]).mean(),
                                  seed_pp=' / '.join(f'{v:.3f}' for v in 100*diff.mean(1))))
        # Optimistic diagnostic bound. Cannot be used for prediction.
        for which in ['old','light']:
            legal=a[which]
            g=a['gold'][:,None]
            best=(legal==g).any(1)
            first=legal[np.arange(len(ids)),a['route_R']]
            difficult.append(dict(split=split,solver=which,n=len(ids),any_channel_correct=int(best.sum()),
                       rule_correct=int((first==g[:,0]).sum()),distinct_options=int((legal!=legal[:,:1]).any(1).sum()),
                       union_with_qwen=int((best|(a['q1536']==g[:,0])).sum())))
    for name,records in [('summary',summary),('seeds',details),('contrasts',contrasts),('slices',slices),
                         ('outer',outer),('oracle',difficult),('masks',mask_log)]:
        write(DOC/(name+'.csv'),records)
if __name__=='__main__':main()
