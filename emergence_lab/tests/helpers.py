"""Adapter di prova usati dai test del runner."""


def bad_run(spec, w):
    w.emit("birth", 0, 0, agent=1, parents=[])
    w.emit("birth", 1, 0, agent=1, parents=[])        # duplicata
