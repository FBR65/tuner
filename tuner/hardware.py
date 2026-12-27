def _ni(*a, **k):
    raise NotImplementedError


class Device:  # pragma: no cover
    def __init__(self, **kw): raise NotImplementedError


Hardware = ModelEstimate = object
plan = _ni
