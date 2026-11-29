"""Batched evaluation of the actual full/ablated classifier; preserve old public return API."""
import argparse, csv, json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Batch
from torch_geometric.nn import global_mean_pool
from sklearn.metrics import roc_auc_score, accuracy_score
from experiment_support import RunConfig, load_data, save_json

def evaluate_checkpoint(model_path,test_file,device='auto',batch_size=256,output_prefix=None,invalid_policy=None):
    from train import GNN, ClassifierNetwork, GraphOnlyClassifier
    checkpoint=torch.load(model_path,map_location='cpu',weights_only=False)
    cfg=RunConfig(**checkpoint.get('config',{}))
    if invalid_policy is not None:
        if checkpoint.get('config') and invalid_policy != cfg.invalid_policy:
            raise ValueError('Evaluation exclusion policy must match training metadata')
        cfg.invalid_policy=invalid_policy
    torch.set_num_threads(cfg.threads)
    prefix=str(test_file).removesuffix('.sdf')
    if Path(prefix).name=='BBBP': raise ValueError('Use ABBBP, consistent with training labels')
    data=load_data(prefix,cfg); ids=sorted(data['graphs'])
    if not ids: raise ValueError('No evaluable molecules')
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if device=='auto' else device)
    def clean(state):
        return {k.removeprefix('_orig_mod.').removeprefix('module.'):v for k,v in state.items()}
    enc=clean(checkpoint['encoder_state_dict']); cls=clean(checkpoint['classifier_state_dict'])
    dim=data['graphs'][ids[0]].x.size(1)
    encoder=GNN({'LR':cfg.encoder_lr,'CHECKPOINT_DIR':'','NAME':'evaluation','SIZE_LAYERS':[dim,64,64,32]}).to(device)
    if 'ecfp_branch.0.weight' in cls: classifier=ClassifierNetwork()
    elif 'final_classifier.0.weight' in cls: classifier=GraphOnlyClassifier()
    else:
        raise ValueError('Unknown legacy classifier schema; no partial weight loading is allowed')
    classifier=classifier.to(device)
    encoder.load_state_dict(enc,strict=True); classifier.load_state_dict(cls,strict=True)
    encoder.eval(); classifier.eval(); probs=[]
    with torch.inference_mode():
        for i in range(0,len(ids),batch_size):
            batch=Batch.from_data_list([data['graphs'][j] for j in ids[i:i+batch_size]]).to(device)
            h=encoder(batch.x,batch.edge_index)
            logits=classifier(global_mean_pool(h,batch.batch),batch.ecfp.view(-1,2048))
            probs.extend(torch.softmax(logits.float(),1)[:,1].cpu().tolist())
    labels=[data['labels'][i] for i in ids]
    if len(set(labels))!=2 or not np.isfinite(probs).all(): raise ValueError('AUC requires both classes and finite probabilities')
    predictions=[int(p>=.5) for p in probs]
    result={'checkpoint':str(Path(model_path).resolve()),'dataset':str(Path(prefix+'.sdf').resolve()),'sdf_sha256':data['sdf_sha256'],
            'roc_auc':float(roc_auc_score(labels,probs)),'accuracy':float(accuracy_score(labels,predictions)),
            'threshold':.5,'evaluated_count':len(ids),'total_records':len(data['labels']),'excluded':data['excluded'],
            'config':checkpoint.get('config',{}),'best_epoch':checkpoint.get('best_epoch',checkpoint.get('epoch',-1)+1)}
    if output_prefix:
        save_json(str(output_prefix)+'.metrics.json',result)
        with open(str(output_prefix)+'.predictions.csv','w',newline='',encoding='utf8') as f:
            writer=csv.writer(f); writer.writerow(['original_index','name','label','probability_1','prediction'])
            writer.writerows(zip(ids,[data['names'][i] for i in ids],labels,probs,predictions))
    return result,ids,predictions

def predict_test(model_path,test_file,device='auto'):
    result,ids,preds=evaluate_checkpoint(model_path,test_file,device)
    aligned=[None]*result['total_records']
    for i,p in zip(ids,preds): aligned[i]=str(p)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 100*result['accuracy'],aligned

def test(model_test_mapa):
    results={}; predictions={}
    for model_path,test_file in model_test_mapa.items():
        accuracy,pred=predict_test(model_path,test_file)
        results[Path(model_path).name]=accuracy; predictions[Path(model_path).name]=pred
    return results,predictions

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True);p.add_argument('--data',required=True)
    p.add_argument('--device',default='auto');p.add_argument('--output',required=True)
    a=p.parse_args(); result,_,_=evaluate_checkpoint(a.checkpoint,a.data,a.device,output_prefix=a.output)
    print(json.dumps(result,ensure_ascii=False,indent=2))
