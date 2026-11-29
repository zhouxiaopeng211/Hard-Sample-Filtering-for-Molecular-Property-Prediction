"""Run isolated seeded experiments; validation-only search, then frozen test evaluation."""
import argparse, csv, hashlib, json, os, subprocess, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path
from experiment_support import RunConfig, DATASETS, VARIANTS, REVISION, load_data, sample_counts, training_sample_counts, source_digest, save_json

ROOT=Path(__file__).resolve().parent

def configuration_id(dataset,cfg):
    tag={'ABBBP':'BBBP','bace':'BACE','clintox':'CT','HIV':'HIV'}.get(dataset,dataset)
    return f'{tag}-H{cfg.hard_ratio*100:g}-R{cfg.random_ratio*100:g}'+('' if cfg.variant=='full' else '-'+cfg.variant)

def one(root,output,dataset,cfg):
    from train import TRAIN, save_vector_to_txt
    cfg.validate(); root=Path(root).resolve(); output=Path(output).resolve()
    train_prefix=root/'train'/('811'+dataset); val_prefix=root/'validation'/dataset
    data=load_data(train_prefix,cfg); val=load_data(val_prefix,cfg)
    k,n=training_sample_counts(data['labels'],cfg)
    signature={'config':asdict(cfg),'source_sha256':source_digest(),'train':data['sdf_sha256'],'validation':val['sdf_sha256']}
    digest=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()[:12]
    run_id=f'{configuration_id(dataset,cfg)}-S{cfg.seed}-{digest}'
    job=output/run_id; job.mkdir(parents=True,exist_ok=True)
    result_file=job/'result.json'
    if result_file.exists():
        result=json.loads(result_file.read_text(encoding='utf8'))
        if result.get('status')=='training_complete' and Path(result['checkpoint']).is_file():
            return result
    lock=job/'.running.lock'
    # Exclusive lock prevents overlapping launches from overwriting the same seed.
    with lock.open('x',encoding='utf8') as f: f.write(str(os.getpid()))
    attempt=job/f'attempt_{1+len(list(job.glob("attempt_*"))):03d}';attempt.mkdir()
    try:
        save_json(attempt/'config.json',signature)
        requested=attempt/'best_model.pth'
        epoch,reduced,listmo,last_accuracy=TRAIN(str(train_prefix),n,k,[8,1,1],cfg.hard_ratio,cfg.random_ratio,str(requested),run_config=cfg)
        reports=list(attempt.glob('*.run.json'))
        if len(reports)!=1: raise RuntimeError('Expected exactly one completed run report')
        result=json.loads(reports[0].read_text(encoding='utf8'))
        # Preserve the old text-summary field layout, with an isolated seed-specific filename.
        legacy_text=['训练集,验证集,测试集比例为:8:1:1\n',
                     [f'文件名：{train_prefix}随机个数： {n} 相似个数:{k} 训练轮数：{epoch} 用到的计算数据占总的比例：{sum(reduced)/(epoch+1)/listmo*100 if listmo>0 else 0} % 准确率：{last_accuracy}'],
                     f"所有模型训练完成，用时 :{result['elapsed_seconds']}秒"]
        save_vector_to_txt(legacy_text,str(Path(result['checkpoint']).with_suffix('.txt')))
        result.update(status='training_complete',dataset=dataset,configuration_id=configuration_id(dataset,cfg),run_id=run_id,attempt=str(attempt))
        save_json(result_file,result);return result
    except BaseException as exc:
        save_json(attempt/'failure.json',{'status':'failed','error':repr(exc),'traceback':traceback.format_exc()})
        raise
    finally:
        lock.unlink(missing_ok=True)

def entries_for(datasets,cfg,seeds,ratios):
    return [{'dataset':ds,'config':asdict(replace(cfg,seed=seed,hard_ratio=h,random_ratio=r))}
            for ds in datasets for h,r in ratios for seed in seeds]

def run_queue(root,output,entries,jobs=1):
    root=Path(root).resolve(); output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    def launch(entry):
        spec=output/'queue_specs'/ (hashlib.sha256(json.dumps(entry,sort_keys=True).encode()).hexdigest()+'.json')
        save_json(spec,entry)
        log=spec.with_name(spec.stem+f'.{time.time_ns()}.log')
        env=os.environ.copy(); env['PYTHONHASHSEED']=str(entry['config']['seed']); env['MPLBACKEND']='Agg'
        env['OMP_NUM_THREADS']=str(entry['config']['threads']);env['MKL_NUM_THREADS']=str(entry['config']['threads'])
        env['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        with log.open('w',encoding='utf8') as f:
            process=subprocess.run([sys.executable,str(ROOT/'experiment_runner.py'),'one','--root',str(root),'--output',str(output),'--spec',str(spec)],env=env,stdout=f,stderr=subprocess.STDOUT)
        record={'entry':entry,'exit_code':process.returncode,'log':str(log)}
        print(json.dumps(record),flush=True);return record
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        records=list(pool.map(launch,entries))
    save_json(output/'last_queue_status.json',records)
    if any(r['exit_code'] for r in records): raise RuntimeError('Some runs failed; inspect last_queue_status.json. Completed runs are retained.')

def completed(output):
    return [json.loads(p.read_text(encoding='utf8')) for p in Path(output).glob('*/result.json')]

def matching(results,entry):
    cfg=entry['config']
    found=[r for r in results if r['dataset']==entry['dataset'] and r['config']==cfg and r['source_sha256']==source_digest()]
    if len(found)!=1: raise ValueError(f'Expected one current-code result for {entry}, got {len(found)}')
    return found[0]

def campaign(root,output,datasets,cfg,seeds,top_k,jobs):
    output=Path(output).resolve(); output.mkdir(parents=True,exist_ok=True)
    ratios=[(h,r) for h in [.1,.3,.5] for r in [0,.25,.5]]
    spec={'revision':REVISION,'source_sha256':source_digest(),'datasets':datasets,'base_config':asdict(cfg),'seeds':seeds,'top_k':top_k,'ratios':ratios}
    campaign_file=output/'campaign.json'
    if campaign_file.exists() and json.loads(campaign_file.read_text(encoding='utf8'))!=json.loads(json.dumps(spec)):
        raise ValueError('Use a new output directory for a changed campaign specification')
    save_json(campaign_file,spec)
    screen=entries_for(datasets,replace(cfg,variant='full'),seeds[:1],ratios)
    save_json(output/'screen_plan.json',screen);run_queue(root,output,screen,jobs)
    results=completed(output); shortlisted={}
    for ds in datasets:
        ranked=sorted([matching(results,e) for e in screen if e['dataset']==ds],key=lambda x:(-x['validation_auc'],x['config']['hard_ratio'],x['config']['random_ratio']))
        shortlisted[ds]=[(r['config']['hard_ratio'],r['config']['random_ratio']) for r in ranked[:top_k]]
    save_json(output/'validation_shortlist.json',shortlisted)
    repeats=[e for ds,pairs in shortlisted.items() for e in entries_for([ds],replace(cfg,variant='full'),seeds[1:],pairs)]
    save_json(output/'repeat_plan.json',repeats);run_queue(root,output,repeats,jobs)
    results=completed(output); selected={};full_final=[]
    for ds,pairs in shortlisted.items():
        scored=[]
        for pair in pairs:
            entries=entries_for([ds],replace(cfg,variant='full'),seeds,[pair])
            score=sum(matching(results,e)['validation_auc'] for e in entries)/len(seeds)
            scored.append((score,pair,entries))
        _,pair,entries=sorted(scored,key=lambda t:(-t[0],t[1]))[0]
        selected[ds]=pair;full_final.extend(entries)
    # Freeze all selections BEFORE any test data are loaded or scored.
    save_json(output/'frozen_selection.json',{'selection_basis':'mean validation ROC-AUC across seeds','selected':selected,'seeds':seeds,'source_sha256':source_digest()})
    ablations=[e for ds,pair in selected.items() for variant in ['no_ecfp','no_hsm','no_cl'] for e in entries_for([ds],replace(cfg,variant=variant),seeds,[pair])]
    save_json(output/'ablation_plan.json',ablations);run_queue(root,output,ablations,jobs)
    from test import evaluate_checkpoint
    results=completed(output)
    for entry in full_final+ablations:
        record=matching(results,entry); prefix=Path(record['attempt'])/'test'
        if not prefix.with_suffix('.metrics.json').exists():
            evaluate_checkpoint(record['checkpoint'],str(Path(root)/'test'/entry['dataset']),cfg.device,output_prefix=str(prefix))
    export_csv(output)

def export_csv(output):
    output=Path(output); rows=[]
    configs={}
    for r in sorted(completed(output),key=lambda x:x['run_id']):
        p=Path(r['attempt'])/'test.metrics.json'; m=json.loads(p.read_text(encoding='utf8')) if p.exists() else {}
        c=r['config'];configs[r['configuration_id']]=[r['configuration_id'],r['dataset'],{'full':'完整模型','no_ecfp':'去 ECFP','no_hsm':'去困难挖掘','no_cl':'去对比学习'}[c['variant']],c['hard_ratio'],c['random_ratio'],3]
        rows.append([r['run_id'],r['configuration_id'],r['config']['seed'],'测试完成' if m else '训练完成',r['validation_auc'],r['best_epoch'],m.get('roc_auc',''),m.get('accuracy',''),r['elapsed_seconds']/60,r['hard_count'],r['random_count'],r['train_class0'],r['train_class1'],r['checkpoint'],str(p) if m else r['attempt'],''])
    with (output/'results_for_table.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['运行 ID','配置 ID','随机种子','状态','最佳验证 AUC','最佳轮次','测试 AUC','测试 Accuracy','耗时（分钟）','困难数/类 k','随机数/类 n','训练 0 类数','训练 1 类数','模型文件','日志/预测来源','备注']);w.writerows(rows)
    with (output/'configurations_for_table.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['配置 ID','数据集','模型变体','困难比例 h','随机比例 r','计划重复']);w.writerows(configs.values())

def benchmark(root,output,datasets,cfg):
    output=Path(output).resolve()
    if list(output.glob('jobs_*')): raise ValueError('Benchmark requires a fresh output directory; cached completed jobs would invalidate timing')
    if cfg.device=='cpu': raise ValueError('Throughput benchmark is intended for the free GPU')
    # Same two jobs and scientific configuration in each trial. No test-set scoring.
    trials=[]
    entries=entries_for(datasets[:2],replace(cfg,variant='full',epochs=8,early_stop_start=301),[2026],[(.3,.25)])
    if len(entries)!=2: raise ValueError('Benchmark requires two datasets')
    for jobs in [1,2]:
        trial=output/f'jobs_{jobs}';started=time.perf_counter();run_queue(root,trial,entries,jobs)
        elapsed=time.perf_counter()-started
        results=completed(trial)
        trials.append({'jobs':jobs,'wall_seconds':elapsed,'completed_epochs':sum(r['epochs_completed'] for r in results),
                       'epochs_per_minute':60*sum(r['epochs_completed'] for r in results)/elapsed,
                       'max_allocated_bytes_per_process':max(r['peak_cuda_memory_bytes'] for r in results)})
    best=max(trials,key=lambda x:x['epochs_per_minute'])
    # Require a useful improvement over sequential execution, otherwise prefer one worker.
    recommended=2 if trials[1]['epochs_per_minute']>trials[0]['epochs_per_minute']*1.1 else 1
    report={'trials':trials,'recommended_jobs_for_these_datasets':recommended,'note':'Do not extrapolate small-dataset memory/throughput to HIV; benchmark HIV separately after data policy is resolved.'}
    save_json(output/'benchmark.json',report);print(json.dumps(report))

def cli(default_variant='full'):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['one','campaign','prepare','export','plan','benchmark'])
    p.add_argument('--root',default=str(ROOT));p.add_argument('--output',default=str(ROOT/'experiments'/'r3'))
    p.add_argument('--dataset',choices=DATASETS,default='bace');p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS))
    p.add_argument('--variant',choices=VARIANTS,default=default_variant);p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--seeds',nargs='+',type=int,default=[2026,2027,2028]);p.add_argument('--top-k',type=int,choices=[2,3,9],default=2)
    p.add_argument('--hard',type=float,default=.3);p.add_argument('--random',type=float,default=.25)
    p.add_argument('--epochs',type=int,default=500);p.add_argument('--patience',type=int,default=50);p.add_argument('--early-stop-start',type=int,default=301)
    p.add_argument('--device',default='auto');p.add_argument('--threads',type=int,default=4);p.add_argument('--jobs',type=int,choices=[1,2,3,4],default=1)
    p.add_argument('--anchor-batch-size',type=int,default=128);p.add_argument('--encoder-chunk-size',type=int,default=1024);p.add_argument('--cls-batch-size',type=int,default=128)
    p.add_argument('--invalid-policy',choices=['error','exclude'],default='error');p.add_argument('--deterministic',action='store_true');p.add_argument('--spec')
    a=p.parse_args()
    cfg=RunConfig(variant=a.variant,seed=a.seed,epochs=a.epochs,patience=a.patience,early_stop_start=a.early_stop_start,
                  device=a.device,threads=a.threads,hard_ratio=a.hard,random_ratio=a.random,
                  anchor_batch_size=a.anchor_batch_size,encoder_chunk_size=a.encoder_chunk_size,cls_batch_size=a.cls_batch_size,
                  invalid_policy=a.invalid_policy,deterministic=a.deterministic).validate()
    if a.command=='one':
        if a.spec:
            entry=json.loads(Path(a.spec).read_text(encoding='utf8')); cfg=RunConfig(**entry['config']); a.dataset=entry['dataset']
        print(json.dumps(one(a.root,a.output,a.dataset,cfg),ensure_ascii=False))
    elif a.command=='campaign':
        if len(a.seeds)!=3 or len(set(a.seeds))!=3: raise ValueError('Use exactly three distinct seeds')
        campaign(a.root,a.output,a.datasets,cfg,a.seeds,a.top_k,a.jobs)
    elif a.command=='export': export_csv(a.output)
    elif a.command=='benchmark': benchmark(a.root,a.output,a.datasets,cfg)
    elif a.command=='plan':
        entries=entries_for(a.datasets,cfg,a.seeds[:1],[(h,r) for h in [.1,.3,.5] for r in [0,.25,.5]])
        save_json(Path(a.output)/'screen_plan.json',entries)
        print(json.dumps({'screen_runs':len(entries),'conditional_total':len(a.datasets)*(9+2*a.top_k+9),'seeds':a.seeds,'top_k':a.top_k}))
    elif a.command=='prepare':
        from experiment_support import hard_matrix
        status=[]
        for ds in a.datasets:
            try:
                for split in ['train','validation','test']:
                    prefix=Path(a.root)/split/(('811' if split=='train' else '')+ds)
                    data=load_data(prefix,cfg)
                    if split=='train' and cfg.uses_hsm:
                        for h in [.1,.3,.5]:
                            k,_=sample_counts(data['labels'],h,.25);hard_matrix(prefix,k,cfg)
                status.append({'dataset':ds,'status':'ready'})
            except Exception as exc:status.append({'dataset':ds,'status':'blocked','error':str(exc)})
            print(json.dumps(status[-1]),flush=True)
        save_json(Path(a.output)/'preflight.json',status)
        if any(x['status']!='ready' for x in status): sys.exit(2)

if __name__=='__main__': cli()
