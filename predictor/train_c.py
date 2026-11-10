"""Isolated Phase C runner. Run from the project root with KERAS_BACKEND=torch.

All task losses, data, prediction metrics and callback policies come from the
original modules. Only dynamic weighting needs a local batch training loop.
GradNorm: https://proceedings.mlr.press/v80/chen18a.html
Uncertainty: https://arxiv.org/abs/1705.07115

$common = @(
    "-m", "predictor.train_c",
    "--dataset", "dataset/data/integration/reaction_dataset_normalized.jsonl",
    "--context-npz", "predictor/embeddings/normalized/context_all.npz",
    "--action-npz", "predictor/embeddings/normalized/r4_c_h_action_all.npz",
    "--output-dir", "predictor/outputs/phaseC"
)

"""
from __future__ import annotations

import os
os.environ.setdefault('KERAS_BACKEND', 'torch')
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import re
import numpy as np
import torch

from .data import load_reactions, load_embeddings, ReactionBatch, sample_key
from .losses import TASKS, multitask_loss
from .model_c import PredictorConfig, build_predictor, trainable_parameters
from .trainer import _check_backend, _to_torch, build_optimizer, run_epoch, predict_test, save_predictions
from .callbacks import TrainingCallbacks


class TaskWeighting(torch.nn.Module):
    """Mask-aware weighting; missing tasks have no auxiliary optimizer gradient.

    Uncertainty s: MSE uses .5 exp(-s)L + .5s; classification uses
    exp(-s)L + .5s (Kendall's approximation). Huber uses the explicit robust
    scale surrogate exp(-s)L + s, not an exact Gaussian likelihood.
    GradNorm learns positive w directly with the paper's L1 norm objective,
    detached targets G_mean * relative_inverse_rate**alpha and sum(w)=5.
    Its L_i(0) is the first valid batch for each task. Maskless tasks are omitted
    from rates/norm objectives and retain their weight during normalization.
    """
    def __init__(self, method='equal', weights=(1.,) * 5, normalize_static=False,
                 expansion_loss='huber', alpha=1.5):
        super().__init__()
        if method not in ('equal', 'static', 'uncertainty', 'gradnorm'):
            raise ValueError('Unknown weighting method')
        values = torch.tensor(weights, dtype=torch.float32)
        if values.shape != (5,) or not torch.isfinite(values).all() or (values < 0).any() or values.sum() <= 0:
            raise ValueError('Expected five finite nonnegative weights with positive sum')
        if method != 'static' and (normalize_static or not torch.equal(values, torch.ones(5))):
            raise ValueError('Custom task weights and normalization require --weighting-method static')
        if normalize_static:
            values = 5 * values / values.sum()
        self.method = method
        self.expansion_loss = expansion_loss
        self.alpha = alpha
        self.register_buffer('static_weights', values)
        self.register_buffer('initial_losses', torch.full((5,), float('nan')))
        self.log_scales = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.tensor(0.)) for _ in TASKS] if method == 'uncertainty' else [])
        self.gradnorm_weights = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.tensor(1.)) for _ in TASKS] if method == 'gradnorm' else [])

    def coefficients(self):
        if self.method == 'uncertainty':
            result = torch.exp(-torch.stack(list(self.log_scales)))
            if self.expansion_loss == 'mse':
                result = result * result.new_tensor([.5, 1., 1., 1., 1.])
            return result
        if self.method == 'gradnorm':
            return torch.stack(list(self.gradnorm_weights))
        return self.static_weights

    def offsets(self):
        if self.method != 'uncertainty':
            return torch.zeros_like(self.static_weights)
        factors = [.5 if self.expansion_loss == 'mse' else 1., .5, .5, .5, .5]
        return torch.stack([factor * scale for factor, scale in zip(factors, self.log_scales)])

    def objective(self, losses, counts):
        # Keep a connected zero for an entirely masked batch.
        total = sum(losses.values()) * 0.
        # Index only active parameters: Adam momentum must not move absent tasks.
        for i, task in enumerate(TASKS):
            if float(counts[task].detach()) <= 0:
                continue
            if self.method == 'uncertainty':
                scale = self.log_scales[i]
                factor = .5 if i == 0 and self.expansion_loss == 'mse' else 1.
                penalty = 1. if i == 0 and self.expansion_loss == 'huber' else .5
                total = total + factor * torch.exp(-scale) * losses[task] + penalty * scale
            elif self.method == 'gradnorm':
                total = total + self.gradnorm_weights[i].detach() * losses[task]
            else:
                total = total + self.static_weights[i] * losses[task]
        return total

    def gradnorm_gradient(self, losses, counts, shared_parameters):
        """Compute only d L_grad / d w, never differentiate its target or W."""
        active = [i for i, task in enumerate(TASKS) if float(counts[task].detach()) > 0]
        if not active:
            return [], None
        norms, ratios = [], []
        for i in active:
            loss = losses[TASKS[i]]
            if torch.isnan(self.initial_losses[i]):
                self.initial_losses[i] = loss.detach().clamp_min(1e-8)
            gradient = torch.autograd.grad(loss, shared_parameters, retain_graph=True, allow_unused=True)
            base_norm = torch.sqrt(sum(g.detach().square().sum() for g in gradient if g is not None))
            norms.append(self.gradnorm_weights[i] * base_norm)
            ratios.append(loss.detach().clamp_min(1e-8) / self.initial_losses[i])
        norms = torch.stack(norms)
        ratios = torch.stack(ratios)
        rates = ratios / ratios.mean().clamp_min(1e-8)
        target = (norms.mean().detach() * rates.pow(self.alpha)).detach()
        auxiliary = (norms - target).abs().sum()
        parameters = [self.gradnorm_weights[i] for i in active]
        gradients = torch.autograd.grad(auxiliary, parameters)
        return list(zip(parameters, gradients)), active

    @torch.no_grad()
    def constrain(self, active=None):
        if self.method == 'uncertainty':
            for scale in self.log_scales:
                scale.clamp_(-10., 10.)
        elif self.method == 'gradnorm' and active:
            inactive = [i for i in range(5) if i not in active]
            budget = 5. - sum(float(self.gradnorm_weights[i]) for i in inactive)
            for i in active:
                self.gradnorm_weights[i].clamp_(min=1e-6)
            denominator = sum(self.gradnorm_weights[i] for i in active)
            for i in active:
                self.gradnorm_weights[i].mul_(budget / denominator)

    def metric_loss(self, metrics):
        coefficients = self.coefficients().detach().cpu().tolist()
        offsets = self.offsets().detach().cpu().tolist()
        return sum(coefficients[i] * metrics[f'{task}_loss'] + offsets[i]
                   for i, task in enumerate(TASKS) if metrics[f'{task}_count'] > 0)


def run_dynamic_epoch(model, batches, weighting, optimizer, auxiliary_optimizer,
                      *, device, expansion_loss, grad_clip_norm=1.):
    model.train(True)
    numerators = dict.fromkeys(TASKS, 0.)
    denominators = dict.fromkeys(TASKS, 0.)
    weighted_numerators = dict.fromkeys(TASKS, 0.)
    shared_layer = [layer for layer in model.layers if layer.name.endswith('_contract')][-1]
    shared = list(shared_layer.parameters())
    if not len(batches):
        raise ValueError('Empty batch iterator')
    for index in range(len(batches)):
        x, y, masks = _to_torch(batches[index], device)
        optimizer.zero_grad(set_to_none=True)
        if auxiliary_optimizer:
            auxiliary_optimizer.zero_grad(set_to_none=True)
        outputs = model(x, training=True)
        _, losses, counts = multitask_loss(y, outputs, masks, expansion_loss=expansion_loss)
        # Capture the weights actually used by this batch before updating them.
        coefficients = weighting.coefficients().detach().cpu().tolist()
        offsets = weighting.offsets().detach().cpu().tolist()
        auxiliary_gradients, active = ([], None)
        if weighting.method == 'gradnorm':
            auxiliary_gradients, active = weighting.gradnorm_gradient(losses, counts, shared)
        total = weighting.objective(losses, counts)
        if any(float(c.detach()) > 0 for c in counts.values()):
            total.backward()
            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
            if auxiliary_optimizer and auxiliary_gradients:
                for parameter, gradient in auxiliary_gradients:
                    parameter.grad = gradient
                auxiliary_optimizer.step()
            weighting.constrain(active)
        for i, task in enumerate(TASKS):
            count = float(counts[task].detach())
            loss = float(losses[task].detach())
            numerators[task] += loss * count
            denominators[task] += count
            weighted_numerators[task] += (coefficients[i] * loss + offsets[i]) * count
    means = {t: numerators[t] / denominators[t] if denominators[t] else 0. for t in TASKS}
    weighted = sum(weighted_numerators[t] / denominators[t] if denominators[t] else 0. for t in TASKS)
    result = dict(loss=weighted, weighted_loss=weighted, unweighted_loss=sum(means.values()))
    result.update({f'{t}_loss': means[t] for t in TASKS})
    result.update({f'{t}_count': denominators[t] for t in TASKS})
    return result


def fit_predictor(model, train_batches, val_batches, *, weighting, epochs=50, lr=3e-4,
                  weight_decay=1e-2, patience=8, output_dir, device=None,
                  expansion_loss='huber', selection_metric='val_unweighted_loss',
                  gradnorm_lr=1e-3, config=None):
    """Reuse original optimizer/callback policies; extend only loss weighting."""
    _check_backend()
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    weighting.to(device)
    optimizer = build_optimizer(model, lr=lr, weight_decay=weight_decay)
    if weighting.method == 'uncertainty':
        optimizer.add_param_group({'params': list(weighting.parameters()), 'weight_decay': 0.})
    auxiliary = (torch.optim.Adam(weighting.parameters(), lr=gradnorm_lr, weight_decay=0.)
                 if weighting.method == 'gradnorm' else None)
    callbacks = TrainingCallbacks(output_dir, patience=patience)
    for epoch in range(1, epochs + 1):
        if weighting.method in ('equal', 'static'):
            weights = dict(zip(TASKS, weighting.coefficients().detach().cpu().tolist()))
            train = run_epoch(model, train_batches, optimizer=optimizer, device=device,
                              weights=weights, expansion_loss=expansion_loss)
            train['weighted_loss'] = train['loss']
            train['unweighted_loss'] = sum(train[f'{t}_loss'] for t in TASKS)
        else:
            train = run_dynamic_epoch(model, train_batches, weighting, optimizer, auxiliary,
                                      device=device, expansion_loss=expansion_loss)
        val = run_epoch(model, val_batches, device=device, expansion_loss=expansion_loss)
        val['unweighted_loss'] = val['loss']
        val['weighted_loss'] = weighting.metric_loss(val)
        # Original callbacks monitor val['loss']; preserve that mechanism and
        # record explicitly what this alias means in this experiment.
        val['loss'] = val['unweighted_loss' if selection_metric == 'val_unweighted_loss' else 'weighted_loss']
        for i, task in enumerate(TASKS):
            train[f'weight_{task}'] = float(weighting.coefficients()[i].detach())
            if weighting.method == 'uncertainty':
                train[f'log_scale_{task}'] = float(weighting.log_scales[i].detach())
        stop = callbacks.on_epoch_end(epoch, train, val, model, optimizer, config or {})
        if callbacks.best_epoch == epoch:
            checkpoint = torch.load(callbacks.checkpoint, map_location=device, weights_only=False)
            checkpoint.update(weighting_state=weighting.state_dict(), optimizer_state=optimizer.state_dict(),
                              weighting_method=weighting.method, selection_metric=selection_metric)
            if auxiliary:
                checkpoint['weighting_optimizer_state'] = auxiliary.state_dict()
            torch.save(checkpoint, callbacks.checkpoint)
        print(f'Epoch {epoch:03d} | train weighted {train["weighted_loss"]:.4f} | '
              f'val unweighted {val["unweighted_loss"]:.4f} | '
              f'val weighted {val["weighted_loss"]:.4f} | lr {optimizer.param_groups[0]["lr"]:.2e}')
        train_batches.on_epoch_end()
        if stop:
            print(f'Early stopping; best epoch {callbacks.best_epoch}')
            break
    checkpoint = callbacks.restore_best(model, device=device)
    weighting.load_state_dict(checkpoint['weighting_state'])
    return model, callbacks


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--context-npz', required=True)
    parser.add_argument('--action-npz', help='Omit for context-only')
    parser.add_argument('--output-dir', default='predictor/outputs/phaseC', help='Root; a unique experiment/seed child is created')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-2)
    parser.add_argument('--patience', type=int, default=8)
    parser.add_argument('--num-blocks', type=int, default=4)
    parser.add_argument('--hidden-dim', '--d-model', dest='hidden_dim', type=int, default=256)
    parser.add_argument('--ffn-dim', '--d-ff', dest='ffn_dim', type=int, default=None)
    parser.add_argument('--dropout', type=float, default=.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--expansion-loss', choices=('huber', 'mse'), default='huber')
    parser.add_argument('--device', default=None)
    parser.add_argument('--activation', choices=('gelu', 'swiglu'), default='gelu')
    parser.add_argument('--norm-type', choices=('layernorm', 'rmsnorm'), default='layernorm')
    parser.add_argument('--norm-position', choices=('pre', 'post'), default='pre')
    parser.add_argument('--weighting-method', choices=('equal', 'static', 'uncertainty', 'gradnorm'), default='equal')
    parser.add_argument('--task-weights', nargs=5, type=float, default=[1.] * 5, metavar='W')
    parser.add_argument('--normalize-task-weights', action='store_true', help='Static only: normalize sum to five')
    parser.add_argument('--selection-metric', choices=('val_unweighted_loss', 'val_weighted_loss'), default='val_unweighted_loss')
    parser.add_argument('--gradnorm-alpha', type=float, default=1.5)
    parser.add_argument('--gradnorm-lr', type=float, default=1e-3)
    parser.add_argument('--experiment-id', default='C_baseline')
    parser.add_argument('--representation', default=None, help='Recorded label; defaults to action NPZ stem or context_only')
    return parser


def create_output_directory(root, settings):
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:10]
    label = re.sub(r'[^A-Za-z0-9_.-]+', '_', f'{settings["experiment_id"]}_{settings["representation"]}')
    base = Path(root) / f'{label}_seed{settings["seed"]}_{digest}'
    base.parent.mkdir(parents=True, exist_ok=True)
    for index in range(10000):
        candidate = base if index == 0 else base.with_name(f'{base.name}_run{index + 1}')
        try:
            candidate.mkdir(exist_ok=False)
            return candidate
        except FileExistsError:
            continue
    raise FileExistsError('Too many existing runs')


def main():
    parser = make_parser()
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        parser.error('epochs, batch-size and patience must be positive')
    for name in ('lr', 'gradnorm_lr', 'weight_decay', 'gradnorm_alpha'):
        value = getattr(args, name)
        if not np.isfinite(value) or value < 0 or (name in ('lr', 'gradnorm_lr') and value == 0):
            parser.error(f'Invalid {name}')
    try:
        weighting = TaskWeighting(args.weighting_method, args.task_weights, args.normalize_task_weights,
                                  args.expansion_loss, args.gradnorm_alpha)
    except ValueError as exc:
        parser.error(str(exc))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    context = load_embeddings(args.context_npz)
    action = load_embeddings(args.action_npz) if args.action_npz else None
    rows = {s: load_reactions(args.dataset, split=s) for s in ('train', 'val', 'test')}
    keys = {s: {sample_key(row) for row in values} for s, values in rows.items()}
    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        if keys[a] & keys[b]:
            raise ValueError(f'Split overlap between {a} and {b}')
    batches = {s: ReactionBatch(values, context, action, batch_size=args.batch_size,
                                shuffle=s == 'train', seed=args.seed) for s, values in rows.items()}
    first = sample_key(rows['train'][0])
    cfg = PredictorConfig(context_dim=len(context[first]), action_dim=len(action[first]) if action else 0,
                          hidden_dim=args.hidden_dim, ffn_dim=args.ffn_dim, num_blocks=args.num_blocks,
                          dropout=args.dropout, activation=args.activation, norm_type=args.norm_type,
                          norm_position=args.norm_position)
    model = build_predictor(cfg, context_only=action is None)
    parameters = trainable_parameters(model)
    print('Trainable predictor parameters:', parameters)
    settings = vars(args).copy()
    settings.update(model=asdict(cfg), representation=args.representation or (Path(args.action_npz).stem if action else 'context_only'),
                    hidden_dim=cfg.hidden_dim, ffn_dim=cfg.ffn_dim, learning_rate=args.lr,
                    trainable_parameters=parameters,
                    weighting_trainable_parameters=sum(p.numel() for p in weighting.parameters()),
                    effective_initial_task_weights=weighting.coefficients().detach().tolist(),
                    task_order=list(TASKS), final_norm='Always retained; follows norm_type',
                    uncertainty_huber='robust scale surrogate exp(-s)*Huber+s',
                    uncertainty_log_scale_bounds=[-10., 10.],
                    gradnorm_shared_parameters=f'block_{cfg.num_blocks}_contract',
                    loss_aliases={'train_loss': 'train_weighted_loss', 'val_loss': args.selection_metric,
                                  'test_loss': 'test_unweighted_loss'})
    out = create_output_directory(args.output_dir, settings)
    settings['resolved_output_dir'] = str(out)
    (out / 'config.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    print('Output directory:', out)
    model, callbacks = fit_predictor(model, batches['train'], batches['val'], weighting=weighting,
                                     epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
                                     patience=args.patience, output_dir=out, device=args.device,
                                     expansion_loss=args.expansion_loss, selection_metric=args.selection_metric,
                                     gradnorm_lr=args.gradnorm_lr, config=settings)
    metrics, raw = predict_test(model, batches['test'], device=args.device or ('cuda' if torch.cuda.is_available() else 'cpu'),
                                expansion_loss=args.expansion_loss)
    metrics['test_unweighted_loss'] = metrics['loss']
    metrics['test_weighted_loss'] = weighting.metric_loss(metrics)
    save_predictions(out / 'test_predictions.jsonl', rows['test'], raw, metrics)
    settings.update(best_epoch=callbacks.best_epoch, best_val_loss=callbacks.best,
                    best_val_unweighted_loss=callbacks.history[callbacks.best_epoch - 1]['val_unweighted_loss'],
                    test_loss=metrics['loss'], test_unweighted_loss=metrics['loss'],
                    best_task_weights=dict(zip(TASKS, weighting.coefficients().detach().cpu().tolist())))
    (out / 'experiment.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    print('Best epoch:', callbacks.best_epoch)
    print('Test masked loss:', metrics['loss'])
    print('Test results:', out / 'test_predictions.jsonl')


if __name__ == '__main__':
    main()
