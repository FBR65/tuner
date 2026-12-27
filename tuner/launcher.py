def _ni(*a, **k):
    raise NotImplementedError


Cluster = Node = object
rank_of = rescale_grad_accum = shared_fs_probe = slurm_command = torchrun_command = \
    effective_batch = load_cluster = validate_cluster = dist_env = _ni
