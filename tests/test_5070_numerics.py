from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'experiments/polish-splade-2026-10/queues'))
from queue_5070_numerics import validate_log
from queue_5070_numerics import save_scaler, restore_scaler


def test_verified_skipped_overflow_with_finite_weights_can_recover():
    assert validate_log({'loss': 2., 'base_loss': .6, 'grad_norm': float('nan')},
                        step_was_skipped=True, parameters_finite=lambda: True)


@pytest.mark.parametrize('key', ['loss', 'base_loss'])
def test_nonfinite_loss_is_fatal_even_when_amp_skips(key):
    with pytest.raises(RuntimeError, match=key):
        validate_log({key: float('nan')}, step_was_skipped=True, parameters_finite=lambda: True)


@pytest.mark.parametrize('skipped,finite', [(False, True), (True, False)])
def test_nonfinite_gradient_without_safe_amp_recovery_is_fatal(skipped, finite):
    with pytest.raises(RuntimeError):
        validate_log({'loss': 2., 'grad_norm': float('inf')},
                     step_was_skipped=skipped, parameters_finite=lambda: finite)


def test_finite_log_needs_no_parameter_scan():
    def unexpected_scan():
        raise AssertionError('No scan needed for a finite gradient')
    assert not validate_log({'loss': 2., 'grad_norm': 70}, step_was_skipped=False, parameters_finite=unexpected_scan)


def test_scaler_state_survives_checkpoint_resume(tmp_path):
    class Scaler:
        def __init__(self, scale):
            self.scale = scale
        def state_dict(self):
            return {'scale': self.scale, '_growth_tracker': 17}
        def load_state_dict(self, state):
            self.scale = state['scale']
            assert state['_growth_tracker'] == 17
    save_scaler(Scaler(32768), tmp_path)
    fresh = Scaler(65536)
    assert restore_scaler(fresh, tmp_path)
    assert fresh.scale == 32768
