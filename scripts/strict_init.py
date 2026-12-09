"""Strict, weight-only initialization from a pretraining checkpoint.

Post-training starts from the pretrained weights with a fresh optimizer and scheduler. Every tensor of the
checkpoint has to load into the model, and a mismatch stops the run. Call `install` before `wam.trainer` or
`wam.runtime` is imported, because the trainer binds the loader at import time.
"""
import json

import wam.training.checkpoint as checkpoint

_ZERO_FIELDS = ("missing", "skipped_shape", "skipped_type", "unexpected")


def install(*, expected_step=None, full_coverage=True):
    """Replace the checkpoint loader with a strict one and return the dict that receives the load record.

    expected_step: pretraining step the checkpoint must carry, or None to accept any step.
    full_coverage: also require that every model tensor is covered by the checkpoint and that the proprioception
        encoders and the adapters of the understanding expert match the model.
    """
    original_compatible = checkpoint.load_compatible_state_dict
    original_load = checkpoint.load_wam_checkpoint
    reports, record = {}, {}

    def compatible(module, state, name, **kwargs):
        report = original_compatible(module, state, name, **kwargs)
        assert all(report[key] == 0 for key in _ZERO_FIELDS), (name, report)
        if full_coverage:
            assert report["compatible"] == len(module.state_dict()), (name, report)
        reports[name] = report
        return report

    def strict_load(model, path):
        reports.clear()
        result = original_load(model, path)
        assert "mot" in reports, sorted(reports)
        if expected_step is not None:
            assert result["step"] == expected_step, (result["step"], expected_step)
        if full_coverage:
            expected = {"mot"} | {
                name for name in ("proprio_encoder", "action_proprio_encoder") if getattr(model, name) is not None
            }
            assert set(reports) == expected, (sorted(reports), sorted(expected))
            adapters = model.understanding.adapter_state_dict()
            assert result["understanding"].keys() == adapters.keys()
            for key, value in adapters.items():
                if hasattr(value, "shape"):
                    assert value.shape == result["understanding"][key].shape, key
        record.update(step=result["step"], checkpoint=str(path), modules=dict(reports))
        print("PRETRAINED_INITIALIZATION_PASS", json.dumps(record, default=str), flush=True)
        return result

    checkpoint.load_compatible_state_dict = compatible
    checkpoint.load_wam_checkpoint = strict_load
    import wam.trainer as trainer_module

    trainer_module.load_wam_checkpoint = strict_load
    return record
