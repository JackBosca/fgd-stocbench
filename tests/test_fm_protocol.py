"""CPU coverage for the native FM optimizer schedule and evaluation samplers."""

import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import Callback, ModelCheckpoint
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from stocbench.callbacks.ema import EMA
from stocbench.models.fm import FlowMatchingModel


class AffineVelocity(nn.Module):
    out_channels = 1

    def __init__(self):
        super().__init__()
        self.coefficient = nn.Parameter(torch.tensor(0.25))
        self.times = []

    def forward(self, inputs, t):
        self.times.append(t.detach().clone())
        return inputs[:, :-1].sum(dim=1, keepdim=True) + self.coefficient * inputs[:, -1:] + t.view(-1, 1, 1, 1)


class UpdateRecorder(Callback):
    def __init__(self, ema):
        self.ema = ema
        self.updates = {}
        self.resumed = None
        self.last_step = 0

    def on_train_epoch_start(self, trainer, pl_module):
        self.last_step = trainer.global_step
        if self.resumed is None and trainer.global_step and not self.updates:
            parameter = next(pl_module.net.parameters())
            state = trainer.optimizers[0].state[parameter]
            self.resumed = (trainer.global_step, state["step"].item(), self.ema.state_dict()["last_step"])

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.global_step != self.last_step:
            self.last_step = trainer.global_step
            self.updates[trainer.global_step] = trainer.optimizers[0].param_groups[0]["lr"]


def fit_tiny_model(model, directory, epochs, ckpt_path=None):
    ema = EMA(decay=0.999)
    recorder = UpdateRecorder(ema)
    checkpoint = ModelCheckpoint(
        dirpath=directory,
        filename="{epoch:04d}",
        save_top_k=-1,
        every_n_epochs=1,
        save_on_train_epoch_end=True,
    )
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=epochs,
        accumulate_grad_batches=2,
        callbacks=[ema, checkpoint, recorder],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        limit_val_batches=0,
    )
    cond = torch.ones(8, 1, 1, 2, 2)
    target = cond * 0.5
    trainer.fit(model, train_dataloaders=DataLoader(TensorDataset(cond, target), batch_size=2), ckpt_path=ckpt_path)
    return trainer, recorder


class FMProtocolTests(unittest.TestCase):
    def test_cosine_starts_on_next_optimizer_update_after_full_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, initial = fit_tiny_model(FlowMatchingModel(AffineVelocity()), root / "first", 1)
            self.assertEqual(first.global_step, 2)
            self.assertEqual(initial.updates, {1: 1e-4, 2: 1e-4})
            full = next((root / "first").glob("epoch=*.ckpt"))
            schedule = {"start_step": 2, "end_step": 6, "min_lr": 5e-5}
            continued = FlowMatchingModel(AffineVelocity(), lr_schedule=schedule)
            trainer, trace = fit_tiny_model(continued, root / "resume", 4, ckpt_path=str(full))
            self.assertEqual(trace.resumed, (2, 2.0, 2))
            self.assertEqual(trainer.global_step, 8)
            self.assertEqual(set(trace.updates), set(range(3, 9)))
            for step, rate in trace.updates.items():
                progress = min(1.0, (step - 2) / 4)
                self.assertEqual(rate, 5e-5 + 2.5e-5 * (1 + math.cos(math.pi * progress)))
            self.assertEqual(continued.hparams.lr_schedule, schedule)

    def test_euler_default_and_heun_both_use_100_velocity_evaluations(self):
        for channels in (1, 2):
            cond = torch.arange(1.0, 2 * channels + 1).reshape(2, channels, 1, 1)
            for integrator, steps in (("euler", 100), ("heun", 50)):
                with self.subTest(channels=channels, integrator=integrator):
                    model = FlowMatchingModel(AffineVelocity(), integrator=integrator)
                    torch.manual_seed(42)
                    expected = torch.randn_like(cond[:, :1])
                    if integrator == "euler":
                        times = torch.linspace(0.0, 1.0, steps + 1)
                        intervals = ((time, next_time - time) for time, next_time in zip(times[:-1], times[1:]))
                    else:
                        intervals = ((expected.new_tensor(step / steps), 1 / steps) for step in range(steps))
                    fixed = cond.sum(dim=1, keepdim=True)
                    for time, dt in intervals:
                        first = fixed + 0.25 * expected + time
                        if integrator == "heun":
                            second = fixed + 0.25 * (expected + dt * first) + (time + dt)
                            expected = expected + (dt / 2) * (first + second)
                        else:
                            expected = expected + dt * first
                    torch.manual_seed(42)
                    sample, trajectory = model.sample(cond, sampling_schedule=("u", steps), return_steps=True)
                    torch.testing.assert_close(sample, expected, rtol=0, atol=0)
                    torch.testing.assert_close(trajectory[-1], sample, rtol=0, atol=0)
                    self.assertEqual(len(trajectory), steps)
                    self.assertEqual(len(model.net.times), 100)
                    self.assertEqual(steps * model.evaluations_per_step, 100)
                    if integrator == "heun":
                        torch.testing.assert_close(model.net.times[-1], torch.ones(2), rtol=0, atol=0)
        self.assertEqual(FlowMatchingModel(AffineVelocity()).integrator, "euler")
        self.assertEqual(FlowMatchingModel(AffineVelocity(), integrator="rk4").evaluations_per_step, 4)

    def test_rejects_invalid_schedule(self):
        with self.assertRaisesRegex(ValueError, "start_step < end_step"):
            FlowMatchingModel(AffineVelocity(), lr_schedule={"start_step": 1, "end_step": 1, "min_lr": 5e-5})

    def test_training_only_bf16_compile_keeps_native_checkpoint_keys(self):
        for channels in (1, 2):
            class Probe(nn.Module):
                out_channels = 1

                def __init__(self, inputs):
                    super().__init__()
                    self.layer = nn.Conv2d(inputs, 1, 1)
                    self.dtypes = []

                def forward(self, x, t):
                    output = self.layer(x)
                    self.dtypes.append(output.dtype)
                    return output

            model = FlowMatchingModel(
                Probe(channels + 1), unet_precision="bf16", compile_unet=True, compile_batch_size=4,
            )
            keys = set(model.state_dict())
            compiled = Mock(wraps=model.net.forward)
            with patch("torch.compile", return_value=compiled):
                model.on_fit_start()
            full = torch.ones(4, 1, channels, 2, 2)
            for batch in (full, full[:1]):
                loss = model.compute_loss(batch, batch)
                self.assertEqual(loss.dtype, torch.float32)
                loss.backward()
            self.assertEqual(compiled.call_count, 1)
            self.assertEqual(model.net.dtypes, [torch.bfloat16, torch.bfloat16])
            model.eval()
            model.sample(full[:, 0], sampling_schedule=("u", 1))
            self.assertEqual(model.net.dtypes[-1], torch.float32)
            self.assertEqual(compiled.call_count, 1)
            self.assertEqual(set(model.state_dict()), keys)
