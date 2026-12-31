ALLOWED_FAMILIES = {'cpr', 'cf_marginal_set'}

BACKBONE_INVARIANTS = {
    'hidden_size': 256,
    'num_props': 8,
    'num_iteration': 4,
    'proposal_generator_mode': 'slot_hungarian',
    'proposal_match_mode': 'per_sample',
    'proposal_feature_downsample': 4,
    'proposal_fusion_mode': 'center_width_learnable',
    'proposal_width_power': 1.0,
    'gaussian_mode': 'fixed',
    'proposal_kernel': 'gaussian',
    'peak_beta_parameterization': 'direct',
}


def apply_protocol(args, name='unified_paper'):
    if name != 'unified_paper':
        raise ValueError('Unsupported PC-Net++ protocol: %s' % name)
    protocol = args.setdefault('protocol', {})
    dataset = args['dataset']
    selection = protocol.setdefault('selection_split', 'test')
    if selection not in ('test', 'val') or not dataset.get(selection + '_data'):
        raise ValueError('Missing data for the selection split: %s' % selection)
    if (selection == 'val' and dataset['val_data'] == dataset.get('test_data')
            and not dataset.get('allow_val_equals_test', False)):
        raise ValueError('Validation and test data must be distinct')

    protocol.update(mode=name, strict_train_vocab=False,
                    deterministic_eval_mask=True, correct_negative_peak_delta=True,
                    score_masked_only=False)
    args['model']['config'].update(proposal_match_mode='per_sample',
                                   correct_width_fusion=True,
                                   skip_negative_eval=True,
                                   deterministic_eval_mask=True)
    train = args.setdefault('train', {})
    train.setdefault('num_workers', 16)
    train.setdefault('val_num_workers', 1)
    return args


def validate_config(args):
    model = args['model']['config']
    qvhighlights = args.get('dataset', {}).get('dataset') == 'QVHighlights'
    for key, expected in BACKBONE_INVARIANTS.items():
        if qvhighlights and key == 'proposal_feature_downsample':
            expected = 1
        actual = model.get(key)
        if actual != expected:
            raise ValueError('backbone invariant %s=%r, expected %r' % (
                key, actual, expected))
    fusion_alpha = float(model.get('proposal_fusion_alpha', 0.5))
    if not 0.0 < fusion_alpha < 1.0:
        raise ValueError('proposal_fusion_alpha must be in (0, 1)')

    candidates = args.get('evaluation', {}).get('selector_candidates', [])
    for candidate in candidates:
        family = candidate.get('family')
        if family not in ALLOWED_FAMILIES:
            raise ValueError('unsupported CPR family: %r' % family)
        if candidate.get('mode', 'raw') != 'raw':
            raise ValueError('PC-Net++ requires raw CF scores')
        if int(candidate.get('views', 1)) != 1:
            raise ValueError('PC-Net++ requires a single view')
        if family == 'cpr':
            if int(candidate.get('boundary_topk', 0)) != 2:
                raise ValueError('CPR requires boundary_topk=2')
            if 'boundary_alpha' not in candidate:
                raise ValueError('CPR requires boundary_alpha')
        elif family == 'cf_marginal_set':
            if not qvhighlights:
                raise ValueError('marginal set deletion is QV-only')
            if float(candidate.get('fuse_alpha', 0.0)) < 0.0:
                raise ValueError('fuse_alpha must be non-negative')
