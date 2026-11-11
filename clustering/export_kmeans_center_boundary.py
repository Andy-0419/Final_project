"""Extract saved full-Train K=16 center/boundary samples without fitting."""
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
    parser.add_argument('--output', default='clustering/cluster_samples/full_train384_k16_center_boundary.csv')
    args = parser.parse_args()
    run, output = Path(args.run_dir), Path(args.output)
    if output.exists():
        raise FileExistsError(f'Existing output will not be overwritten: {output}')
    stem = 'raw_kmeans_k16'
    config = json.loads((run/'config.json').read_text(encoding='utf-8'))
    manifest = json.loads((run/'data_manifest.json').read_text(encoding='utf-8'))
    if fingerprint(config['embedding_path'])['sha256'] != manifest['embedding']['sha256']:
        raise ValueError('Embedding file changed since the saved experiment')
    with np.load(run/'labels'/f'{stem}_train.npz', allow_pickle=False) as saved:
        keys, labels, original_rows = saved['keys'], saved['labels'], saved['row_indices']
    assert len(keys) == len(set(keys)) == len(labels) == 89488
    assert set(labels.tolist()) == set(range(16))
    bundle = joblib.load(run/'models'/f'{stem}.joblib')
    assert bundle['algorithm'] == 'kmeans' and bundle['condition'] == 'raw'
    centers = np.asarray(bundle['model'].cluster_centers_, dtype=np.float64)
    assert centers.shape == (16,384)
    with np.load(config['embedding_path'], allow_pickle=False) as source:
        np.testing.assert_array_equal(source['keys'][original_rows], keys)
        # Only saved Train indices enter any distance calculation.
        x = source['embeddings'][original_rows]
    assert x.shape == (89488,384) and np.isfinite(x).all()
    distances = np.empty((len(x),16), dtype=np.float64)
    for start in range(0,len(x),1024):
        batch = x[start:start+1024].astype(np.float64)
        for cluster in range(16):
            delta = batch-centers[cluster]
            distances[start:start+len(batch),cluster] = np.sqrt(np.einsum('ij,ij->i',delta,delta))
    assigned_distance = distances[np.arange(len(x)),labels].copy()
    distances[np.arange(len(x)),labels] = np.inf
    other_cluster = distances.argmin(axis=1)
    other_distance = distances[np.arange(len(x)),other_cluster]
    margin = other_distance-assigned_distance
    # Tiny float32-fit/float64-distance rounding differences are kept, not clamped.
    if margin.min() < -1e-6:
        raise ValueError('Saved labels are inconsistent with the saved centroids and embeddings')
    selected = []
    for cluster in range(16):
        members = np.flatnonzero(labels==cluster)
        center = members[np.lexsort((keys[members],assigned_distance[members]))[:10]]
        remaining = members[~np.isin(members,center)]
        boundary = remaining[np.lexsort((keys[remaining],margin[remaining]))[:10]]
        assert len(center) == len(boundary) == 10 and not set(center)&set(boundary)
        selected.extend((cluster,'center',int(i)) for i in center)
        selected.extend((cluster,'boundary',int(i)) for i in boundary)
    assert len(selected)==len({str(keys[i]) for _,_,i in selected})==320
    wanted = {str(keys[i]):int(original_rows[i]) for _,_,i in selected}
    metadata = {}
    with (run/'aligned_metadata.jsonl').open(encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if r.get('key') not in wanted:
                continue
            assert r['split']=='train'
            assert int(r['_embedding_row_index'])==wanted[r['key']]
            assert r['key'] not in metadata
            metadata[r['key']] = r
            if len(metadata)==len(wanted):
                break
    assert len(metadata)==320
    fields = ['cluster_id','sample_type','dataset','source_dataset','agent_response','current_user',
              'distance_to_centroid','distance_margin','nearest_other_cluster_id']
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for cluster,kind,i in selected:
            r = metadata[str(keys[i])]
            writer.writerow({'cluster_id':cluster,'sample_type':kind,'dataset':r['dataset'],
                             'source_dataset':r['source_dataset'],'agent_response':r['agent_response'],
                             'current_user':r.get('current_user',''),
                             'distance_to_centroid':float(assigned_distance[i]),
                             'distance_margin':float(margin[i]),
                             'nearest_other_cluster_id':int(other_cluster[i])})
    with output.open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==320 and list(rows[0])==fields
    for cluster in range(16):
        for kind in ('center','boundary'):
            group = [r for r in rows if int(r['cluster_id'])==cluster and r['sample_type']==kind]
            assert len(group)==10
            values = [float(r['distance_to_centroid'] if kind=='center' else r['distance_margin']) for r in group]
            assert values==sorted(values)
    print(json.dumps({'output':str(output),'rows':320,'clusters':16,'center_per_cluster':10,
                      'boundary_per_cluster':10,'sample_key_overlap':False,
                      'margin_definition':'nearest_other_centroid_distance - assigned_centroid_distance',
                      'minimum_margin_all_train':float(margin.min()),
                      'negative_rounding_margin_samples':int((margin<0).sum()),
                      'fit_predict_or_validation_test_evaluation':False},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
