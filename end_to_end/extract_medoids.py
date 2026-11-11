"""Extract nearest-to-centroid actual Train vectors, without fitting/predicting."""
import argparse
import csv
import hashlib
import json
import numpy as np
from .config import DEFAULT_MEDOID_MANIFEST, DEFAULT_MEDOID_VECTORS, DEFAULT_VECTORS, resolve


def sha(path):
    h = hashlib.sha256()
    with resolve(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',default='clustering/outputs/real/run_20261110_144104_451543')
    args = parser.parse_args()
    run = resolve(args.run_dir)
    output, proof_path = resolve(DEFAULT_MEDOID_VECTORS),resolve(DEFAULT_MEDOID_MANIFEST)
    details_path = resolve('end_to_end/assets/action_bank_k16_medoid_samples.csv')
    if any(p.exists() for p in (output,proof_path,details_path)):
        raise FileExistsError('Medoid artifacts already exist; they will not be overwritten')
    config = json.loads((run/'config.json').read_text(encoding='utf-8'))
    manifest = json.loads((run/'data_manifest.json').read_text(encoding='utf-8'))
    embedding_path = resolve(config['embedding_path'])
    label_path = run/'labels/raw_kmeans_k16_train.npz'
    if sha(embedding_path)!=manifest['embedding']['sha256']:
        raise ValueError('Original embedding SHA256 changed; extraction stopped')
    raw_hash = sha(DEFAULT_VECTORS)
    centers = np.load(resolve(DEFAULT_VECTORS),allow_pickle=False)
    original = np.load(resolve('clustering/cluster_samples/kmeans_k16_centroids.npy'),allow_pickle=False)
    if centers.shape!=(16,384) or centers.dtype!=np.float32 or not np.isfinite(centers).all() or not np.array_equal(centers,original):
        raise ValueError('Action Bank differs from the original full-Train centroids')
    with np.load(label_path,allow_pickle=False) as d:
        keys,labels,indices = d['keys'].astype(str),d['labels'],d['row_indices']
    if len(keys)!=len(set(keys)) or len(keys)!=89488 or not (len(keys)==len(labels)==len(indices)) or set(labels.tolist())!=set(range(16)):
        raise ValueError('Full Train label/key/cluster structure is invalid')
    with np.load(embedding_path,allow_pickle=False) as source:
        if not np.array_equal(source['keys'][indices],keys):
            raise ValueError('Train labels and embedding rows are misaligned; extraction stopped')
        x = source['embeddings'][indices]
    if x.shape!=(89488,384) or x.dtype!=np.float32 or not np.isfinite(x).all():
        raise ValueError('Train embedding matrix is invalid')
    selected, distances = [], []
    for cluster in range(16):
        members = np.flatnonzero(labels==cluster)
        delta = x[members].astype(np.float64)-centers[cluster].astype(np.float64)
        dist = np.sqrt(np.einsum('ij,ij->i',delta,delta))
        rank = np.lexsort((keys[members],dist))
        selected.append(int(members[rank[0]]))
        distances.append(float(dist[rank[0]]))
    wanted = dict(zip(keys.tolist(),indices.tolist()))
    seen, metadata = set(),{}
    selected_keys = {str(keys[i]) for i in selected}
    parsed = 0
    with (run/'aligned_metadata.jsonl').open(encoding='utf-8') as f:
        for line in f:
            row=json.loads(line); parsed+=1
            key=row.get('key')
            if key not in wanted:
                continue
            if row.get('split')!='train' or key in seen or int(row['_embedding_row_index'])!=wanted[key]:
                raise ValueError('Train metadata split/key/index alignment failed; extraction stopped')
            seen.add(key)
            if key in selected_keys:
                metadata[key]=row
            if len(seen)==len(keys):
                break
    if len(seen)!=len(keys) or len(metadata)!=16:
        raise ValueError('Missing Train metadata; extraction stopped')
    vectors = x[selected].copy()
    assert vectors.shape==(16,384) and np.isfinite(vectors).all() and len(selected_keys)==16
    assert all(int(labels[i])==cluster for cluster,i in enumerate(selected))
    # No output is written until ALL Train alignment checks have succeeded.
    np.save(output,vectors,allow_pickle=False)
    np.testing.assert_array_equal(np.load(output,allow_pickle=False),x[selected])
    assert sha(DEFAULT_VECTORS)==raw_hash
    rows=[]
    for cluster,i in enumerate(selected):
        r=metadata[str(keys[i])]
        rows.append({'action_id':cluster,'cluster_id':cluster,'key':str(keys[i]),
                     'embedding_row_index':int(indices[i]),'split':'train','dataset':r['dataset'],
                     'source_dataset':r['source_dataset'],'agent_response':r['agent_response'],
                     'current_user':r.get('current_user',''),'distance_to_raw_centroid':distances[cluster],
                     'action_vector_norm':float(np.linalg.norm(vectors[cluster]))})
    with details_path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    proof={'definition':'Nearest actual assigned Train response to its raw cluster centroid by Euclidean distance; key breaks ties. Not the pairwise-distance-sum medoid.',
           'source_split':'train','condition':'full_train384_kmeans_k16','alignment_verified':True,
           'action_ids':list(range(16)),'shape':[16,384],'dtype':'float32','normalization_applied':False,
           'raw_centroid_sha256':raw_hash,'vector_sha256':sha(output),'embedding_sha256':sha(embedding_path),
           'labels_sha256':sha(label_path),'labels_path':str(label_path),
           'metadata_path':str(run/'aligned_metadata.jsonl'),'verified_train_samples':len(seen),
           'metadata_records_parsed':parsed,'selected_samples':rows,'validation_test_samples_used':0,
           'fit_or_prediction_performed':False}
    proof_path.write_text(json.dumps(proof,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({'output':str(output),'shape':list(vectors.shape),'norms':np.linalg.norm(vectors,axis=1).tolist(),
                      'train_alignment_verified':len(seen),'selected_train_keys':len(selected_keys)},ensure_ascii=False))


if __name__=='__main__':
    main()
