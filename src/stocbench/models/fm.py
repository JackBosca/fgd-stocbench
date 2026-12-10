import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseGenerativeModel


class FlowMatchingModel(BaseGenerativeModel):
    """Conditional flow matching (optimal-transport path, ODE sampling)."""

    def __init__(
        self,
        net: nn.Module,
        sigma_min: float = 0.001,
        lr: float = 1e-4,
        weight_decay: float = 0.0,
        integrator: str = "euler",
        lr_schedule: dict[str, int | float] | None = None,
        unet_precision: str = "fp32",
        compile_unet: bool = False,
        compile_batch_size: int | None = None,
    ):
        super().__init__()
        if integrator not in ("euler", "heun", "rk4"):
            raise ValueError(f"unknown integrator: {integrator}")
        if lr_schedule is not None:
            lr_schedule = dict(lr_schedule)
            if (
                lr_schedule.keys() != {"start_step", "end_step", "min_lr"}
                or type(lr_schedule["start_step"]) is not int
                or type(lr_schedule["end_step"]) is not int
                or not 0 <= lr_schedule["start_step"] < lr_schedule["end_step"]
                or type(lr_schedule["min_lr"]) not in (int, float)
                or not math.isfinite(lr_schedule["min_lr"])
                or not 0 < lr_schedule["min_lr"] <= lr
            ):
                raise ValueError("lr_schedule requires 0 <= start_step < end_step and 0 < min_lr <= lr")
        if unet_precision not in ("fp32", "bf16"):
            raise ValueError(f"unknown training U-Net precision: {unet_precision}")
        if compile_unet and (type(compile_batch_size) is not int or compile_batch_size < 1):
            raise ValueError("compile_unet requires a positive compile_batch_size")
        self.save_hyperparameters(ignore=["net"])
        self._assign_init_args(locals())
        self._compiled_forward = None

    def on_fit_start(self):
        if self.compile_unet:
            # Compile a callable so the registered U-Net keeps its checkpoint keys.
            self._compiled_forward = torch.compile(
                self.net.forward, backend="inductor", fullgraph=True, dynamic=False,
                options={"fallback_random": True, "triton.cudagraphs": False},
            )

    def on_before_optimizer_step(self, optimizer):
        if self.lr_schedule is None:
            return
        step = self.global_step + 1
        start, end = self.lr_schedule["start_step"], self.lr_schedule["end_step"]
        progress = min(1.0, max(0.0, (step - start) / (end - start)))
        floor = self.lr_schedule["min_lr"]
        lr = floor + (self.lr - floor) * (1 + math.cos(math.pi * progress)) / 2
        for group in optimizer.param_groups:
            group["lr"] = lr

    def on_train_epoch_end(self):
        if self.lr_schedule is not None:
            self.log("train/learning_rate", self.trainer.optimizers[0].param_groups[0]["lr"])

    @property
    def evaluations_per_step(self) -> int:
        return {"euler": 1, "heun": 2, "rk4": 4}[self.integrator]

    def phi_t(self, x_0: torch.Tensor, x_1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Interpolate x_0 -> x_1 at t; t: [B]."""
        t = t.view(-1, 1, 1, 1)
        return (1 - (1 - self.sigma_min) * t) * x_0 + t * x_1

    def v_t(self, x_0: torch.Tensor, x_1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Target vector field at t."""
        return x_1 - (1 - self.sigma_min) * x_0

    def sample_x0(self, cond: torch.Tensor) -> torch.Tensor:
        """Draw from the base distribution. cond: [B, C, H, W]"""
        return torch.randn_like(cond[:, : self.net.out_channels])

    def compute_loss(self, target: torch.Tensor, cond: torch.Tensor):
        """Flow matching loss.

        target: [B, 1, C, H, W]
        cond: [B, S, C, H, W]
        """
        cond, x_1 = self._unpack(target, cond)
        x_0 = torch.randn_like(x_1)
        t = torch.rand(x_1.shape[0], device=x_1.device)

        x_t = self.phi_t(x_0, x_1, t)
        inputs = torch.cat([cond, x_t], dim=1)
        training = self.training and torch.is_grad_enabled()
        forward = self.net
        if training and self._compiled_forward is not None and len(inputs) == self.compile_batch_size:
            forward = self._compiled_forward
        if training and self.unet_precision == "bf16":
            with torch.autocast(device_type=inputs.device.type, dtype=torch.bfloat16):
                velocity = forward(inputs, t)
            velocity = velocity.float()
        else:
            velocity = forward(inputs, t)
        return F.mse_loss(velocity[:, -x_t.shape[1] :], self.v_t(x_0, x_1, t))

    @torch.no_grad()
    def sample(self, cond: torch.Tensor, *, sampling_schedule: tuple[str, int] = ("u", 1), return_steps: bool = False):
        """Sample next frame by ODE integration.

        cond: [B, C, H, W]
        """

        def v(t, x):
            return self.net(torch.cat([cond, x], dim=1), t.expand(x.shape[0]))[:, -x.shape[1] :]

        return self._integrate(v, self.sample_x0(cond), sampling_schedule, return_steps)

    def _integrate(self, v, x: torch.Tensor, sampling_schedule: tuple[str, int], return_steps: bool):
        """Integrate dx = v(t, x) dt from x at t=0 to t=1 on the schedule's time grid."""
        kind, num_steps = sampling_schedule
        if self.integrator == "heun" and kind == "u":
            if type(num_steps) is not int or num_steps < 1:
                raise ValueError("Heun requires a positive integer step count")
            # cFGD uses these uniform times and a constant step size.
            step_size = 1 / num_steps
            intervals = ((x.new_tensor(step / num_steps), step_size) for step in range(num_steps))
        else:
            ts = self._sample_times(num_steps, kind, x.device, x.dtype)
            intervals = ((t0, t1 - t0) for t0, t1 in zip(ts[:-1], ts[1:]))
        steps = []
        for t0, dt in intervals:
            x = self._step(v, x, t0, dt)
            steps.append(x)
        return (x, torch.stack(steps)) if return_steps else x

    def _step(self, v, x: torch.Tensor, t: torch.Tensor, dt: float | torch.Tensor) -> torch.Tensor:
        """Advance one step of dx = v(t, x) dt."""
        if self.integrator == "euler":
            return x + dt * v(t, x)
        k1 = v(t, x)
        if self.integrator == "heun":
            predictor = x + dt * k1
            k2 = v(t + dt, predictor)
            return x + (dt / 2) * (k1 + k2)
        k2 = v(t + dt / 2, x + dt * k1 / 2)
        k3 = v(t + dt / 2, x + dt * k2 / 2)
        k4 = v(t + dt, x + dt * k3)
        return x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6

    @staticmethod
    def _sample_times(num_steps: int, kind: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if kind == "u":
            return torch.linspace(0.0, 1.0, num_steps + 1, device=device, dtype=dtype)
        if kind == "l":
            tail = torch.logspace(-3, 0, num_steps, device=device, dtype=dtype)
            tail = (tail - tail[0]) / (tail[-1] - tail[0])
            return torch.cat([tail.new_zeros(1), tail])
        raise ValueError(f"unknown schedule: {kind}")
