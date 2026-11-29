"""Exceptions for components that depend on material not distributed with this repository."""


class MissingScorerError(RuntimeError):
    """Raised when a step needs the PhaKIR evaluation pipeline, which is not distributed."""


SCORER_MISSING_MESSAGE = (
    "The reported scores were computed with the evaluation pipeline of the PhaKIR organisers "
    "(Rueckert et al., PhaKIR challenge paper, Medical Image Analysis 109:103945, 2026, "
    "doi:10.1016/j.media.2026.103945), which is not distributed with this repository. "
    "Use `python -m frozen_backbones.eval.export_predictions` to write predictions in the PhaKIR PNG layout."
)

OBSERVE_ROLE_MESSAGE = (
    "This role carries observation videos that are scored during training. Scoring needs the "
    "evaluation pipeline of the PhaKIR organisers, which is not distributed with this repository, "
    "so training aborts before the model is built. The roles `final_hidden` and `companion` train "
    "without evaluation; write predictions afterwards with `python -m frozen_backbones.eval.export_predictions`. "
    "See also: Rueckert et al., doi:10.1016/j.media.2026.103945."
)
