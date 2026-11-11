"""Sample saved Train clusters, excluding the exact earlier center/boundary keys."""
import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from .data_loader import fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', default='clustering/outputs/real/run_20261110_144104_451543')
    parser.add_argument('--exclude-csv', default='clustering/cluster_samples/full_train384_k16_center_boundary.csv')
    parser.add_argument('--output', default='clustering/cluster_samples/full_train384_k16_random20_seed42.csv')
    parser.add_argument('--random-seed', type=int, default=42)
    args = parser.parse_args()
    run, output = Path(args.run_dir), Path(args.output)
    if output.exists():
        raise FileExistsError(f'Existing file will not be overwritten: {output}')
    with Path(args.exclude_csv).open(encoding='utf-8-sig', newline='') as f:
        previous = list(csv.DictReader(f))
    assert len(previous) == 320
    config = json.loads((run/'config.json').read_text(encoding='utf-8'))
    manifest = json.loads((run/'data_manifest.json').read_text(encoding='utf-8'))
    assert fingerprint(config['embedding_path'])['sha256'] == manifest['embedding']['sha256']
    with np.load(run/'labels/raw_kmeans_k16_train.npz', allow_pickle=False) as d:
        keys, labels, original_rows = d['keys'], d['labels'], d['row_indices']
    assert len(keys) == len(set(keys)) == len(labels) == 89488
    assert set(labels.tolist()) == set(range(16))
    bundle = joblib.load(run/'models/raw_kmeans_k16.joblib')
    assert bundle['condition'] == 'raw' and bundle['algorithm'] == 'kmeans'
    centers = np.asarray(bundle['model'].cluster_centers_, dtype=np.float64)
    assert centers.shape == (16,384)
    with np.load(config['embedding_path'], allow_pickle=False) as source:
        np.testing.assert_array_equal(source['keys'][original_rows], keys)
        x = source['embeddings'][original_rows]
    # The older CSV has no keys. Reproduce its original deterministic ranking
    # exactly, then verify its nine columns before trusting the recovered keys.
    distance = np.empty((len(x),16), dtype=np.float64)
    for start in range(0,len(x),1024):
        batch = x[start:start+1024].astype(np.float64)
        for cluster in range(16):
            delta = batch-centers[cluster]
            distance[start:start+len(batch),cluster] = np.sqrt(np.einsum('ij,ij->i',delta,delta))
    assigned = distance[np.arange(len(x)),labels].copy()
    distance[np.arange(len(x)),labels] = np.inf
    other = distance.argmin(axis=1)
    margin = distance[np.arange(len(x)),other]-assigned
    recovered, random_samples = [], []
    rng = np.random.default_rng(args.random_seed)
    for cluster in range(16):
        members = np.flatnonzero(labels==cluster)
        center = members[np.lexsort((keys[members],assigned[members]))[:10]]
        remaining = members[~np.isin(members,center)]
        boundary = remaining[np.lexsort((keys[remaining],margin[remaining]))[:10]]
        recovered.extend((cluster,'center',int(i)) for i in center)
        recovered.extend((cluster,'boundary',int(i)) for i in boundary)
        pool = members[~np.isin(members,np.concatenate([center,boundary]))]
        assert len(pool) >= 20
        random_samples.extend((cluster,int(i)) for i in rng.choice(pool,20,replace=False))
    excluded_keys = {str(keys[i]) for _,_,i in recovered}
    chosen_keys = {str(keys[i]) for _,i in random_samples}
    assert len(excluded_keys) == len(chosen_keys) == 320 and not excluded_keys & chosen_keys
    wanted = {str(keys[i]):int(original_rows[i]) for _,_,i in recovered}
    wanted.update({str(keys[i]):int(original_rows[i]) for _,i in random_samples})
    metadata = {}
    with (run/'aligned_metadata.jsonl').open(encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if r.get('key') not in wanted:
                continue
            assert r['split']=='train' and int(r['_embedding_row_index'])==wanted[r['key']]
            assert r['key'] not in metadata
            metadata[r['key']] = r
            if len(metadata)==len(wanted):
                break
    assert len(metadata)==640
    for old,(cluster,kind,i) in zip(previous,recovered):
        r = metadata[str(keys[i])]
        assert int(old['cluster_id'])==cluster and old['sample_type']==kind
        for field in ('dataset','source_dataset','current_user','agent_response'):
            assert old[field]==r.get(field,'')
        assert int(old['nearest_other_cluster_id'])==int(other[i])
        np.testing.assert_allclose([float(old['distance_to_centroid']),float(old['distance_margin'])],
                                   [assigned[i],margin[i]],rtol=1e-10,atol=1e-12)
    fields = ['cluster_id','dataset','source_dataset','current_user','agent_response','key','embedding_row_index']
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for cluster,i in random_samples:
            r = metadata[str(keys[i])]
            writer.writerow({'cluster_id':cluster,'dataset':r['dataset'],'source_dataset':r['source_dataset'],
                             'current_user':r.get('current_user',''),'agent_response':r['agent_response'],
                             'key':str(keys[i]),'embedding_row_index':int(original_rows[i])})
    with output.open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==len({r['key'] for r in rows})==320
    assert not {r['key'] for r in rows} & excluded_keys
    assert [int(r['cluster_id']) for r in rows]==sorted(int(r['cluster_id']) for r in rows)
    assert all(sum(int(r['cluster_id'])==c for r in rows)==20 for c in range(16))
    print(json.dumps({'output':str(output),'rows':320,'clusters':16,'samples_per_cluster':20,
                      'random_seed':args.random_seed,'previous_center_boundary_keys_verified':320,
                      'overlapping_sample_keys':0,'fit_or_predict_performed':False,
                      'validation_test_used':False},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
