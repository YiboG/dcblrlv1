"""Lightweight spawn entry: receive context before loading solver modules."""


def initialize(payload):
    # Windows spawn otherwise loads solver modules before draining each pipe,
    # serializing heavy imports while the parent creates the pool.
    import pickle
    from deck_rl_v2.static_deck import _worker_init
    _worker_init(*pickle.loads(payload))
