"""Shared run configuration, reproducibility and immutable molecular data caches."""
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib, json, os, random
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from SDF_dispose import molecule_to_pyg_graph

REVISION = '20261126-original-ablation'
DATASETS = ('ABBBP', 'bace', 'clintox', 'HIV')
VARIANTS = ('full', 'no_ecfp', 'no_hsm', 'no_cl')
_DATA = {}

@dataclass
class RunConfig:
    variant: str = 'full'
    seed: int = 2026
    epochs: int = 500
    encoder_lr: float = 1e-3
    classifier_lr: float = 1e-5
    patience: int = 50
    early_stop_start: int = 301  # zero-based epoch; shared across all variants
    cls_batch_size: int = 128
    anchor_batch_size: int = 128
    encoder_chunk_size: int = 1024
    threads: int = 4
    device: str = 'auto'
    invalid_policy: str = 'error'
    cache_dir: str = ''
    hard_ratio: float = .3
    random_ratio: float = .25
    deterministic: bool = False

    @property
    def uses_hsm(self):
        return self.variant in ('full', 'no_ecfp')

    def validate(self):
        if self.variant not in VARIANTS: raise ValueError(self.variant)
        if not 0 <= self.hard_ratio <= 1 or not 0 <= self.random_ratio <= .5:
            raise ValueError('Hard ratio must be in [0,1]; random ratio is capped at 0.5. Pool counts are checked separately.')
        if not 0 <= self.seed < 2**32: raise ValueError('Seed must fit NumPy uint32 seeding')
        if self.epochs < 1 or self.cls_batch_size < 2 or self.anchor_batch_size < 1 or self.encoder_chunk_size < 1 or self.threads < 1:
            raise ValueError('Invalid training budget or batch size')
        if self.patience < 1 or self.early_stop_start < 0: raise ValueError('Invalid early stopping')
        if self.invalid_policy not in ('error','exclude'): raise ValueError(self.invalid_policy)
        return self

def seed_everything(config):
    config.validate()
    random.seed(config.seed); np.random.seed(config.seed); torch.manual_seed(config.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(config.seed)
    torch.set_num_threads(config.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = config.deterministic
    torch.use_deterministic_algorithms(config.deterministic)
    # GPU scatter reductions can remain nondeterministic in the default throughput mode.

def fingerprint(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def source_digest():
    root=Path(__file__).parent
    files=['train.py','experiment_support.py','experiment_runner.py','test.py','matrix_make.py','SDF_dispose.py']
    return hashlib.sha256(''.join(fingerprint(root/f) for f in files).encode()).hexdigest()

def load_data(prefix, config=None):
    config=config or RunConfig()
    path=Path(str(prefix)+'.sdf').resolve()
    key=(str(path),path.stat().st_mtime_ns,path.stat().st_size)
    if key not in _DATA:
        cache_root=Path(config.cache_dir) if config.cache_dir else path.parent.parent/'experiment_cache'
        cache_root.mkdir(parents=True,exist_ok=True)
        # Cache is keyed by both SDF and feature-code content, independent of seed/ratio.
        content_hash=fingerprint(path)
        feature_hash=fingerprint(Path(__file__).parent/'SDF_dispose.py')
        from rdkit import rdBase
        cache_key=hashlib.sha256((content_hash+feature_hash+rdBase.rdkitVersion+'ecfp4-2048-v1').encode()).hexdigest()
        cache=cache_root/(cache_key+'.pt')
        if cache.exists():
            data=torch.load(cache,map_location='cpu',weights_only=False)
        else:
            labels=[]; graphs={}; names={}; excluded=[]
            gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
            for i,mol in enumerate(Chem.SDMolSupplier(str(path))):
                labels.append(None)
                if mol is None:
                    excluded.append({'index':i,'reason':'RDKit parse/sanitize failure'}); continue
                if not mol.HasProp('name') or mol.GetProp('name') != f'name{i}':
                    raise ValueError(f'{path}: name/index mismatch at {i}')
                if not mol.HasProp('Active') or mol.GetProp('Active') not in ('0','1'):
                    raise ValueError(f'{path}: invalid/missing binary label at {i}')
                if mol.GetNumAtoms()==0: raise ValueError(f'{path}: zero atoms at {i}')
                graph=molecule_to_pyg_graph(mol)
                array=np.zeros(2048,dtype=np.float32)
                DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mol),array)
                graph.ecfp=torch.from_numpy(array).view(1,-1)
                graphs[i]=graph; names[i]=mol.GetProp('name'); labels[i]=int(mol.GetProp('Active'))
            data={'labels':labels,'graphs':graphs,'names':names,'excluded':excluded,'sdf_sha256':content_hash,'path':str(path),'feature_sha256':feature_hash,'rdkit_version':rdBase.rdkitVersion}
            tmp=cache.with_suffix(f'.{os.getpid()}.tmp'); torch.save(data,tmp); os.replace(tmp,cache)
        _DATA[key]=data
    data=_DATA[key]
    if data['excluded'] and config.invalid_policy=='error':
        raise ValueError(f"{path}: excluded records require explicit --invalid-policy exclude: {data['excluded']}")
    return data

def extract_labels(prefix, config=None):
    data=load_data(prefix,config)
    return ([None if x is None else str(x) for x in data['labels']],
            [data['names'][i] for i,y in enumerate(data['labels']) if y==0],
            [data['names'][i] for i,y in enumerate(data['labels']) if y==1])

def precompute(indices,prefix,config=None):
    data=load_data(prefix,config); ids=[int(i) for i in indices if int(i) in data['graphs']]
    return [data['graphs'][i] for i in ids],ids,[data['names'][i] for i in ids]

def sample_counts(labels,hard_ratio,random_ratio):
    c0=labels.count(0); c1=labels.count(1); m=min(c0,c1)
    k=int(m*hard_ratio); n=int((m-k)*random_ratio)
    if k+n < 1 or k+n > min(c0,c1-1):
        raise ValueError(f'Invalid per-class subset: k={k}, n={n}, N0={c0}, N1={c1}')
    return k,n


def training_sample_counts(labels, config):
    # The two ablations without HSM have no fixed per-class subset counts.
    if not config.uses_hsm:
        return 0, 0
    return sample_counts(labels, config.hard_ratio, config.random_ratio)

def hard_matrix(prefix,k,config):
    if not config.uses_hsm:
        raise ValueError('This variant does not use HSM subsets')
    data=load_data(prefix,config)
    ids0=np.array([i for i,y in enumerate(data['labels']) if y==0],dtype=np.int64)
    ids1=np.array([i for i,y in enumerate(data['labels']) if y==1],dtype=np.int64)
    result=np.zeros((len(ids1),2*k+1),dtype=np.int64); result[:,-1]=ids1
    if k==0: return result
    src=Path(prefix); stem=src.parent.parent/'matrix'/src.name
    paths=[Path(str(stem)+f'_similarity_active_{label}.csv') for label in [0,1]]
    cache_root=Path(config.cache_dir) if config.cache_dir else src.parent.parent/'experiment_cache'
    cache_root.mkdir(parents=True,exist_ok=True)
    cache_key=hashlib.sha256((data['sdf_sha256']+''.join(fingerprint(p) for p in paths)+str(k)+config.invalid_policy+'stable-hard-float64-v2').encode()).hexdigest()
    cache_path=cache_root/(cache_key+'.npy')
    if cache_path.exists(): return np.load(cache_path,allow_pickle=False)
    for label,ids in [(0,ids0),(1,ids1)]:
        path=Path(str(stem)+f'_similarity_active_{label}.csv')
        df=pd.read_csv(path,index_col=0)
        expected_rows=[f'active1_{i}' for i in ids1]; expected_cols=[f'active{label}_{i}' for i in ids]
        if config.invalid_policy=='exclude' and data['excluded']:
            excluded={str(x['index']) for x in data['excluded']}
            extra_rows=set(df.index)-set(expected_rows); extra_cols=set(df.columns)-set(expected_cols)
            if any(x.removeprefix('active1_') not in excluded for x in extra_rows) or any(x.removeprefix(f'active{label}_') not in excluded for x in extra_cols):
                raise ValueError(f'Unexpected matrix IDs: {path}')
            if list(x for x in df.index if x in expected_rows)!=expected_rows or list(x for x in df.columns if x in expected_cols)!=expected_cols:
                raise ValueError(f'Matrix molecule ID/order mismatch: {path}')
            df=df.loc[expected_rows,expected_cols]
        elif list(df.index)!=expected_rows or list(df.columns)!=expected_cols:
            raise ValueError(f'Matrix molecule ID/order mismatch: {path}')
        # Keep the original CSV precision: float32 can turn nearby scores into ties.
        values=df.to_numpy(dtype=np.float64)
        if not np.isfinite(values).all() or values.min() < -1e-6 or values.max() > 1+1e-6:
            raise ValueError(f'Invalid similarities: {path}')
        if label==1: np.fill_diagonal(values,np.inf)
        indices=np.argsort(-values if label==0 else values,axis=1,kind='stable')[:,:k]
        result[:,label*k:(label+1)*k]=ids[indices]
    tmp=cache_path.with_suffix(f'.{os.getpid()}.tmp')
    with tmp.open('wb') as f: np.save(f,result,allow_pickle=False)
    os.replace(tmp,cache_path)
    return result

def subset_matrix(prefix,hard,n,k,config,cycle):
    if not config.uses_hsm:
        raise ValueError('This variant does not use HSM subsets')
    data=load_data(prefix,config); ids0=[i for i,y in enumerate(data['labels']) if y==0]; ids1=[i for i,y in enumerate(data['labels']) if y==1]
    rng=random.Random(config.seed+100003*cycle)
    result=np.empty((len(ids1),2*(n+k)+1),dtype=np.int64)
    for row,anchor in enumerate(ids1):
        hn=hard[row,:k].tolist(); hp=hard[row,k:2*k].tolist()
        hn_set=set(hn); hp_set=set(hp)
        neg=rng.sample([x for x in ids0 if x not in hn_set],n)+hn
        pos=rng.sample([x for x in ids1 if x not in hp_set and x!=anchor],n)+hp
        result[row]=neg+pos+[anchor]
    graph_array=np.empty(result.shape,dtype=object)
    for idx in np.ndindex(result.shape): graph_array[idx]=data['graphs'][int(result[idx])]
    ids=np.unique(result).tolist()
    return result,graph_array,[data['graphs'][i] for i in ids],ids

def seed_path(path,config):
    path=Path(path); tag=f'_{config.variant}_h{config.hard_ratio:g}_r{config.random_ratio:g}_seed{config.seed}'
    if tag not in path.stem: path=path.with_name(path.stem+tag+path.suffix)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists(): raise FileExistsError(f'Refusing to overwrite completed checkpoint: {path}')
    return str(path)

def save_json(path,value):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8'); os.replace(tmp,p)

def checkpoint_metadata(config,prefix,validation_prefix,epoch,auc):
    return {'revision':REVISION,'config':asdict(config),'source_sha256':source_digest(),'validation_auc':auc,'best_epoch':epoch+1,
            'train_sha256':load_data(prefix,config)['sdf_sha256'],'validation_sha256':load_data(validation_prefix,config)['sdf_sha256'],
            'excluded_train':load_data(prefix,config)['excluded'],'excluded_validation':load_data(validation_prefix,config)['excluded']}
