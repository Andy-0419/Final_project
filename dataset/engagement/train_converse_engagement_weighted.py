"""Train Engagement E0 baseline on CONVERSE translated participant turns.

pip install torch transformers scikit-learn numpy
python dataset/engagement/train_converse_engagement.py --epochs 8 --batch-size 32
Output: dataset/data/reaction/converse/en/repaired/engagement_e0_* (no new folders)
"""
from __future__ import annotations
import argparse,json,random
from collections import Counter
from pathlib import Path
import numpy as np

def load(path):
    with path.open(encoding='utf-8') as f:return [json.loads(x) for x in f if x.strip()]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir',type=Path,default=Path('dataset/data/reaction/converse/en/repaired'))
    ap.add_argument('--model',default='sentence-transformers/all-MiniLM-L6-v2')
    ap.add_argument('--epochs',type=int,default=8)
    ap.add_argument('--batch-size',type=int,default=32)
    ap.add_argument('--lr',type=float,default=1e-3)
    ap.add_argument('--weight-decay',type=float,default=0.01)
    ap.add_argument('--weight-alpha',type=float,default=0.5,help='0=unweighted, 1=fully balanced')
    ap.add_argument('--patience',type=int,default=3)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--max-length',type=int,default=256)
    ap.add_argument('--allow-incomplete-qc',action='store_true')
    args=ap.parse_args()
    if not 0.0 <= args.weight_alpha <= 1.0:
        ap.error('--weight-alpha must be between 0 and 1')
    import torch
    from torch import nn
    from torch.utils.data import DataLoader,Dataset
    from transformers import AutoModel,AutoTokenizer
    from sklearn.metrics import classification_report,confusion_matrix,f1_score,balanced_accuracy_score
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(args.seed)
    root=args.data_dir.resolve()
    qc_path=root/'qc_summary.json'
    if not args.allow_incomplete_qc:
        if not qc_path.exists():raise RuntimeError('QC summary missing. Run qc_converse_repaired.py first.')
        if not json.loads(qc_path.read_text(encoding='utf-8')).get('ready_for_training'):
            raise RuntimeError('QC incomplete; inspect qc_summary.json')
    splits={s:load(root/f'engagement_{s}.jsonl') for s in ('train','val','test')}
    subjects={s:{str(r['subject_id']) for r in rows} for s,rows in splits.items()}
    for a,b in [('train','val'),('train','test'),('val','test')]:
        if subjects[a]&subjects[b]:raise RuntimeError(f'Subject leakage: {a}/{b}')
    for split,rows in splits.items():
        for r in rows:
            if not isinstance(r.get('text_en'),str) or not r['text_en'].strip():raise RuntimeError(f'Missing text: {split}')
            if int(r['engagement_label']) not in (0,1,2):raise RuntimeError('Invalid class')
        print(split,len(rows),Counter(int(r['engagement_label']) for r in rows),'subjects',len(subjects[split]))
    tokenizer=AutoTokenizer.from_pretrained(args.model)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    encoder=AutoModel.from_pretrained(args.model).to(device)
    for p in encoder.parameters():p.requires_grad=False
    encoder.eval()
    class TextDataset(Dataset):
        def __init__(self,rows):self.rows=rows
        def __len__(self):return len(self.rows)
        def __getitem__(self,i):
            r=self.rows[i];return r['text_en'],int(r['engagement_label'])
    def collate(batch):
        texts,labels=zip(*batch)
        tok=tokenizer(list(texts),padding=True,truncation=True,max_length=args.max_length,return_tensors='pt')
        return tok,torch.tensor(labels,dtype=torch.long)
    loaders={s:DataLoader(TextDataset(rows),batch_size=args.batch_size,shuffle=False,collate_fn=collate)
             for s,rows in splits.items()}
    # Precompute embeddings once: frozen encoder does not change across epochs.
    @torch.inference_mode()
    def encode(loader):
        hs=[];ys=[]
        for tok,y in loader:
            tok={k:v.to(device) for k,v in tok.items()}
            out=encoder(**tok).last_hidden_state
            mask=tok['attention_mask'].unsqueeze(-1)
            h=(out*mask).sum(dim=1)/mask.sum(dim=1).clamp(min=1)
            hs.append(h.cpu());ys.append(y)
        return torch.cat(hs),torch.cat(ys)
    print('Encoding on',device)
    embeddings={s:encode(loader) for s,loader in loaders.items()}
    del encoder
    if device.type=='cuda':torch.cuda.empty_cache()
    dim=embeddings['train'][0].shape[1]
    head=nn.Linear(dim,3).to(device)
    optimizer=torch.optim.AdamW(head.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    y_train=embeddings['train'][1]
    counts=torch.bincount(y_train,minlength=3).float()
    if (counts==0).any():raise RuntimeError('All three classes must appear in train split')
    balanced=counts.sum()/(3.0*counts)
    weights=(1.0-args.weight_alpha)+args.weight_alpha*balanced
    loss_fn=nn.CrossEntropyLoss(weight=weights.to(device))
    print('Class counts:',counts.int().tolist(),'class weights:',[round(v,4) for v in weights.tolist()])
    best=-1.0;best_state=None;wait=0;history=[]
    @torch.no_grad()
    def evaluate(split):
        x,y=embeddings[split];head.eval()
        pred=head(x.to(device)).argmax(-1).cpu().numpy()
        true=y.numpy()
        return {'macro_f1':float(f1_score(true,pred,average='macro',zero_division=0)),
                'balanced_accuracy':float(balanced_accuracy_score(true,pred)),
                'report':classification_report(true,pred,labels=[0,1,2],output_dict=True,zero_division=0),
                'confusion_matrix':confusion_matrix(true,pred,labels=[0,1,2]).tolist()},pred
    x_train,y_train=embeddings['train'];n=len(y_train)
    for epoch in range(1,args.epochs+1):
        head.train();idx=torch.randperm(n);total=0
        for ids in idx.split(args.batch_size):
            x=x_train[ids].to(device);y=y_train[ids].to(device)
            optimizer.zero_grad();loss=loss_fn(head(x),y);loss.backward();optimizer.step()
            total+=loss.item()*len(ids)
        val,_=evaluate('val')
        history.append({'epoch':epoch,'train_loss':total/n,'val_macro_f1':val['macro_f1'],'val_balanced_accuracy':val['balanced_accuracy']})
        print(f'Epoch {epoch}: loss={total/n:.4f} val_macro_f1={val["macro_f1"]:.4f} val_bal_acc={val["balanced_accuracy"]:.4f}')
        if val['macro_f1']>best+1e-6:
            best=val['macro_f1'];best_state={k:v.detach().cpu().clone() for k,v in head.state_dict().items()};best_epoch=epoch;wait=0
        else:
            wait+=1
            if wait>=args.patience:break
    head.load_state_dict(best_state)
    val,_=evaluate('val');test,preds=evaluate('test')
    # Majority baseline learned ONLY from train labels.
    majority=Counter(y_train.tolist()).most_common(1)[0][0]
    majority_preds=np.full(len(embeddings['test'][1]),majority)
    majority_f1=float(f1_score(embeddings['test'][1].numpy(),majority_preds,average='macro',zero_division=0))
    tag=f'alpha_{args.weight_alpha:g}'.replace('.','p')
    model_dir=Path('dataset/data/models/engagement')
    model_dir.mkdir(parents=True,exist_ok=True)
    ckpt=model_dir/f'engagement_e0_{tag}_best.pt'
    torch.save({'head_state_dict':best_state,'encoder_name':args.model,'embedding_dim':dim,
                'labels':{'0':'disengaged','1':'managing','2':'engaged'},'seed':args.seed,
                'best_epoch':best_epoch,'max_length':args.max_length,
                'weight_alpha':args.weight_alpha,'class_weights':weights.tolist()},ckpt)
    results={'config':vars(args)|{'data_dir':str(root)},'best_epoch':best_epoch,
             'class_counts':counts.int().tolist(),'class_weights':weights.tolist(),
             'majority_test_macro_f1':majority_f1,'val':val,'test':test,'history':history}
    (root/f'engagement_e0_{tag}_metrics.json').write_text(json.dumps(results,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    with (root/f'engagement_e0_{tag}_test_predictions.jsonl').open('w',encoding='utf-8') as f:
        for r,p in zip(splits['test'],preds):
            f.write(json.dumps({'sample_id':r['sample_id'],'subject_id':r['subject_id'],
                                'true':int(r['engagement_label']),'pred':int(p)},ensure_ascii=False)+'\n')
    print('Best epoch:',best_epoch,'val macro-F1:',round(best,4),'test macro-F1:',round(test['macro_f1'],4),
          'test balanced accuracy:',round(test['balanced_accuracy'],4),'majority baseline:',round(majority_f1,4))
    print('Test confusion matrix (rows=true, cols=pred):',test['confusion_matrix'])
    print('Saved:',ckpt)
if __name__=='__main__':main()
