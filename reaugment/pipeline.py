import json
import math
import os
import random
from dataclasses import asdict, dataclass
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import KFold
from torch import nn, optim
from torch.utils.data import DataLoader, Subset, TensorDataset

from data_provider.data_factory import data_provider
from model.iTransformer import Model as ITransformerModel
from utils.metrics import metric


@dataclass
class DatasetPreset:
    name: str
    data: str
    root_path: str
    data_path: str
    freq: str
    target: str = "OT"
    features: str = "M"


@dataclass
class ReAugmentConfig:
    seed: int = 2023
    device: str = "cuda"
    work_dir: str = "./reaugment_outputs"
    num_workers: int = 4

    seq_len: int = 96
    label_len: int = 48
    pred_len: int = 96

    d_model: int = 256
    n_heads: int = 8
    e_layers: int = 2
    d_ff: int = 256
    dropout: float = 0.1
    factor: int = 1
    activation: str = "gelu"
    embed: str = "timeF"
    use_norm: bool = True
    class_strategy: str = "projection"
    output_attention: bool = False

    few_shot_ratio: float = 0.2
    anchor_ratio: float = 0.5
    model_zoo_size: int = 4

    # Predictor training is aligned to the original iTransformer training style.
    forecast_lr: float = 1e-4
    forecast_batch_size: int = 32
    forecast_epochs: int = 10
    forecast_patience: int = 3

    zoo_lr: float = 5e-4
    zoo_batch_size: int = 32
    zoo_epochs: int = 5

    vmae_lr: float = 5e-4
    vmae_batch_size: int = 32
    vmae_epochs: int = 10
    vmae_kl_beta: float = 0.1
    mask_rate: float = 0.3

    grpo_lr: float = 1e-3
    grpo_epochs: int = 5
    grpo_group_size: int = 4
    reward_eta: float = 0.01
    reward_eps: float = 1e-6

    augmentation_multiplier: float = 3.0
    augment_target: bool = True
    few_shot_train_points: Optional[int] = None
    forecast_seed: Optional[int] = None
    augment_seed: Optional[int] = None
    save_checkpoints: bool = True


DEFAULT_DATASETS: Dict[str, DatasetPreset] = {
    "ETTh1": DatasetPreset("ETTh1", "ETTh1", "./dataset/ETT-small/", "ETTh1.csv", "h"),
    "ETTh2": DatasetPreset("ETTh2", "ETTh2", "./dataset/ETT-small/", "ETTh2.csv", "h"),
    "ETTm1": DatasetPreset("ETTm1", "ETTm1", "./dataset/ETT-small/", "ETTm1.csv", "t"),
    "ETTm2": DatasetPreset("ETTm2", "ETTm2", "./dataset/ETT-small/", "ETTm2.csv", "t"),
    "Electricity": DatasetPreset(
        "Electricity", "custom", "./dataset/electricity/", "electricity.csv", "h"
    ),
    "Weather": DatasetPreset("Weather", "custom", "./dataset/weather/", "weather.csv", "h"),
    "Traffic": DatasetPreset("Traffic", "custom", "./dataset/traffic/", "traffic.csv", "h"),
    "Exchange": DatasetPreset(
        "Exchange", "custom", "./dataset/exchange_rate/", "exchange_rate.csv", "d"
    ),
}


class ReAugmentPipeline:
    def __init__(self, config: ReAugmentConfig, preset: DatasetPreset):
        self.cfg = config
        self.preset = preset
        self.device = self._resolve_device(config.device)
        self.output_dir = os.path.join(self.cfg.work_dir, self.preset.name)
        os.makedirs(self.output_dir, exist_ok=True)
        self._set_seed(self.cfg.seed)

        self.args = self._build_args_template()
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self.fewshot_dataset = None
        self.fewshot_tensors = None
        self.anchor_tensors = None
        self.model_zoo: List[nn.Module] = []

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "cuda" and torch.cuda.is_available():
            return torch.device("cuda:0")
        return torch.device("cpu")

    @staticmethod
    def _set_seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

    def _build_args_template(self) -> SimpleNamespace:
        return SimpleNamespace(
            data=self.preset.data,
            test_data=self.preset.data,
            val_data=self.preset.data,
            root_path=self.preset.root_path,
            data_path=self.preset.data_path,
            features=self.preset.features,
            target=self.preset.target,
            freq=self.preset.freq,
            var_data_path=None,
            seq_len=self.cfg.seq_len,
            label_len=self.cfg.label_len,
            pred_len=self.cfg.pred_len,
            embed=self.cfg.embed,
            num_workers=self.cfg.num_workers,
            batch_size=self.cfg.forecast_batch_size,
            output_attention=self.cfg.output_attention,
            use_norm=self.cfg.use_norm,
            class_strategy=self.cfg.class_strategy,
            factor=self.cfg.factor,
            d_model=self.cfg.d_model,
            n_heads=self.cfg.n_heads,
            e_layers=self.cfg.e_layers,
            d_ff=self.cfg.d_ff,
            dropout=self.cfg.dropout,
            activation=self.cfg.activation,
        )

    def _forecast_seed(self) -> int:
        return self.cfg.seed if self.cfg.forecast_seed is None else self.cfg.forecast_seed

    def _augment_seed(self) -> int:
        return self.cfg.seed if self.cfg.augment_seed is None else self.cfg.augment_seed

    def _fewshot_sample_count(self, train_dataset) -> int:
        # few_shot_train_points follows the paper's reporting convention:
        # it counts chronological time points before window extraction.
        if self.cfg.few_shot_train_points is not None:
            num = self.cfg.few_shot_train_points - self.cfg.seq_len - self.cfg.pred_len + 1
            return max(1, min(len(train_dataset), int(num)))
        return max(1, int(len(train_dataset) * self.cfg.few_shot_ratio))

    def _load_standard_splits(self) -> None:
        train_dataset, _ = data_provider(self.args, "train")
        val_dataset, _ = data_provider(self.args, "val")
        test_dataset, _ = data_provider(self.args, "test")
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.test_dataset = test_dataset

        fewshot_size = self._fewshot_sample_count(train_dataset)
        self.fewshot_dataset = Subset(train_dataset, list(range(fewshot_size)))
        self.fewshot_tensors = self._dataset_to_tensors(self.fewshot_dataset, shuffle=False)

    def _dataset_to_tensors(
        self,
        dataset,
        shuffle: bool,
        batch_size: int = 1024,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=self.cfg.num_workers,
            drop_last=False,
        )
        xs, ys, xms, yms = [], [], [], []
        for batch_x, batch_y, batch_x_mark, batch_y_mark in loader:
            xs.append(batch_x.float())
            ys.append(batch_y.float())
            xms.append(batch_x_mark.float())
            yms.append(batch_y_mark.float())
        return (
            torch.cat(xs, dim=0),
            torch.cat(ys, dim=0),
            torch.cat(xms, dim=0),
            torch.cat(yms, dim=0),
        )

    def _build_model_args(
        self,
        enc_in: int,
        lr: float,
        batch_size: int,
        seq_len: Optional[int] = None,
        label_len: Optional[int] = None,
        pred_len: Optional[int] = None,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            seq_len=self.cfg.seq_len if seq_len is None else seq_len,
            label_len=self.cfg.label_len if label_len is None else label_len,
            pred_len=self.cfg.pred_len if pred_len is None else pred_len,
            output_attention=self.cfg.output_attention,
            use_norm=self.cfg.use_norm,
            embed=self.cfg.embed,
            freq=self.preset.freq,
            dropout=self.cfg.dropout,
            class_strategy=self.cfg.class_strategy,
            factor=self.cfg.factor,
            d_model=self.cfg.d_model,
            n_heads=self.cfg.n_heads,
            e_layers=self.cfg.e_layers,
            d_ff=self.cfg.d_ff,
            activation=self.cfg.activation,
            enc_in=enc_in,
            dec_in=enc_in,
            c_out=enc_in,
            learning_rate=lr,
            batch_size=batch_size,
        )

    def _forecast_batch(
        self,
        model: nn.Module,
        batch_x: torch.Tensor,
        batch_y: torch.Tensor,
        batch_x_mark: torch.Tensor,
        batch_y_mark: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dec_inp = torch.zeros_like(batch_y[:, -self.cfg.pred_len :, :])
        dec_inp = torch.cat([batch_y[:, : self.cfg.label_len, :], dec_inp], dim=1)
        outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
        f_dim = -1 if self.preset.features == "MS" else 0
        pred = outputs[:, -self.cfg.pred_len :, f_dim:]
        true = batch_y[:, -self.cfg.pred_len :, f_dim:]
        return pred, true

    def _train_forecaster_basic(
        self,
        train_tensors: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        model_args: SimpleNamespace,
        epochs: int,
        lr: float,
        batch_size: int,
        tag: str,
    ) -> nn.Module:
        model = ITransformerModel(model_args, cat_mode="N_cat").float().to(self.device)
        optimizer = optim.Adam(model.parameters(), lr=lr)
        criterion = nn.MSELoss()
        dataset = TensorDataset(*train_tensors)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=self.cfg.num_workers,
            drop_last=True,
        )
        model.train()
        for epoch in range(epochs):
            epoch_loss = 0.0
            step = 0
            for batch_x, batch_y, batch_x_mark, batch_y_mark in loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                batch_x_mark = batch_x_mark.to(self.device)
                batch_y_mark = batch_y_mark.to(self.device)

                optimizer.zero_grad()
                pred, true = self._forecast_batch(model, batch_x, batch_y, batch_x_mark, batch_y_mark)
                loss = criterion(pred, true)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                step += 1
            mean_loss = epoch_loss / max(step, 1)
            print(f"[{tag}] epoch {epoch + 1}/{epochs} loss={mean_loss:.6f}")
        return model

    def _adjust_learning_rate_type1(self, optimizer: optim.Optimizer, base_lr: float, epoch: int) -> None:
        lr = base_lr * (0.5 ** ((epoch - 1) // 1))
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

    def _evaluate_loader_loss(
        self,
        model: nn.Module,
        loader: DataLoader,
        criterion: nn.Module,
    ) -> float:
        model.eval()
        losses: List[float] = []
        with torch.no_grad():
            for batch_x, batch_y, batch_x_mark, batch_y_mark in loader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                pred, true = self._forecast_batch(model, batch_x, batch_y, batch_x_mark, batch_y_mark)
                loss = criterion(pred, true)
                losses.append(loss.item())
        model.train()
        if not losses:
            return float("inf")
        return float(np.mean(losses))

    def _train_forecaster_original_style(
        self,
        train_dataset,
        val_dataset,
        model_args: SimpleNamespace,
        epochs: int,
        lr: float,
        batch_size: int,
        patience: int,
        tag: str,
        checkpoint_name: str,
    ) -> nn.Module:
        model = ITransformerModel(model_args, cat_mode="N_cat").float().to(self.device)
        optimizer = optim.Adam(model.parameters(), lr=lr)
        criterion = nn.MSELoss()
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=self.cfg.num_workers,
            drop_last=True,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=self.cfg.num_workers,
            drop_last=True,
        )

        best_val = float("inf")
        best_state: Optional[Dict[str, torch.Tensor]] = None
        patience_count = 0

        model.train()
        for epoch in range(1, epochs + 1):
            epoch_loss = 0.0
            step = 0
            for batch_x, batch_y, batch_x_mark, batch_y_mark in train_loader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                optimizer.zero_grad()
                pred, true = self._forecast_batch(model, batch_x, batch_y, batch_x_mark, batch_y_mark)
                loss = criterion(pred, true)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                step += 1

            train_loss = epoch_loss / max(step, 1)
            val_loss = self._evaluate_loader_loss(model, val_loader, criterion)
            print(
                f"[{tag}] epoch {epoch}/{epochs} "
                f"train_loss={train_loss:.6f} val_loss={val_loss:.6f}"
            )

            if val_loss < best_val:
                best_val = val_loss
                patience_count = 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if self.cfg.save_checkpoints:
                    torch.save(best_state, os.path.join(self.output_dir, checkpoint_name))
            else:
                patience_count += 1
                print(f"[{tag}] early-stop counter {patience_count}/{patience}")
                if patience_count >= patience:
                    print(f"[{tag}] early stopping triggered")
                    break

            self._adjust_learning_rate_type1(optimizer, lr, epoch + 1)

        if best_state is not None:
            model.load_state_dict(best_state)
        return model

    def _build_model_zoo(self) -> None:
        self._set_seed(self._augment_seed())
        x, y, x_mark, y_mark = self.fewshot_tensors
        total = x.shape[0]
        model_args = self._build_model_args(x.shape[-1], self.cfg.zoo_lr, self.cfg.zoo_batch_size)
        kfold = KFold(
            n_splits=self.cfg.model_zoo_size,
            shuffle=True,
            random_state=self._augment_seed(),
        )
        self.model_zoo = []
        for fold_idx, (train_idx, _) in enumerate(kfold.split(np.arange(total)), start=1):
            fold_tensors = (
                x[train_idx],
                y[train_idx],
                x_mark[train_idx],
                y_mark[train_idx],
            )
            model = self._train_forecaster_basic(
                fold_tensors,
                model_args,
                epochs=self.cfg.zoo_epochs,
                lr=self.cfg.zoo_lr,
                batch_size=self.cfg.zoo_batch_size,
                tag=f"zoo-fold{fold_idx}",
            )
            model.eval()
            self.model_zoo.append(model)

    def _sample_losses_for_model(
        self,
        model: nn.Module,
        tensors: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        dataset = TensorDataset(*tensors)
        loader = DataLoader(
            dataset,
            batch_size=self.cfg.forecast_batch_size,
            shuffle=False,
            num_workers=self.cfg.num_workers,
            drop_last=False,
        )
        sample_losses = []
        with torch.no_grad():
            for batch_x, batch_y, batch_x_mark, batch_y_mark in loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                batch_x_mark = batch_x_mark.to(self.device)
                batch_y_mark = batch_y_mark.to(self.device)
                pred, true = self._forecast_batch(model, batch_x, batch_y, batch_x_mark, batch_y_mark)
                mse = ((pred - true) ** 2).mean(dim=(1, 2))
                sample_losses.append(mse.detach().cpu())
        return torch.cat(sample_losses, dim=0)

    def _identify_anchor_points(self) -> None:
        all_losses = []
        for zoo_idx, model in enumerate(self.model_zoo, start=1):
            losses = self._sample_losses_for_model(model, self.fewshot_tensors)
            print(f"[anchor] collected losses from zoo model {zoo_idx}/{len(self.model_zoo)}")
            all_losses.append(losses)
        loss_matrix = torch.stack(all_losses, dim=1)  # [N, K]
        variance = torch.var(loss_matrix, dim=1, unbiased=False)
        num_anchor = max(1, int(len(variance) * self.cfg.anchor_ratio))
        anchor_indices = torch.topk(variance, k=num_anchor, largest=True).indices
        x, y, x_mark, y_mark = self.fewshot_tensors
        self.anchor_tensors = (
            x[anchor_indices],
            y[anchor_indices],
            x_mark[anchor_indices],
            y_mark[anchor_indices],
            variance[anchor_indices],
        )
        if self.cfg.save_checkpoints:
            torch.save(
                self.anchor_tensors,
                os.path.join(self.output_dir, "anchor_top_variance.pt"),
            )
        print(f"[anchor] selected {num_anchor}/{len(variance)} samples (top {self.cfg.anchor_ratio:.2f})")

    def _vmae_total_len(self) -> int:
        if self.cfg.augment_target:
            return self.cfg.seq_len + self.cfg.pred_len
        return self.cfg.seq_len

    def _build_vmae_sequence(
        self,
        batch_x: torch.Tensor,
        batch_y: torch.Tensor,
        batch_x_mark: torch.Tensor,
        batch_y_mark: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.cfg.augment_target:
            return batch_x, batch_x_mark
        future_y = batch_y[:, -self.cfg.pred_len :, :]
        future_y_mark = batch_y_mark[:, -self.cfg.pred_len :, :]
        pair = torch.cat([batch_x, future_y], dim=1)
        pair_mark = torch.cat([batch_x_mark, future_y_mark], dim=1)
        return pair, pair_mark

    def _split_generated_pair(
        self,
        generated: torch.Tensor,
        x_mark: torch.Tensor,
        y_mark: torch.Tensor,
        original_y: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.cfg.augment_target:
            return generated, original_y, x_mark, y_mark

        x_hat = generated[:, : self.cfg.seq_len, :]
        y_future_hat = generated[:, self.cfg.seq_len :, :]
        y_hat = torch.cat([x_hat[:, -self.cfg.label_len :, :], y_future_hat], dim=1)
        y_mark_hat = torch.cat(
            [x_mark[:, -self.cfg.label_len :, :], y_mark[:, -self.cfg.pred_len :, :]],
            dim=1,
        )
        return x_hat, y_hat, x_mark, y_mark_hat

    def _train_vmae(self) -> nn.Module:
        self._set_seed(self._augment_seed())
        x_anchor, y_anchor, x_mark_anchor, y_mark_anchor, _ = self.anchor_tensors
        total_len = self._vmae_total_len()
        model_args = self._build_model_args(
            enc_in=x_anchor.shape[-1],
            lr=self.cfg.vmae_lr,
            batch_size=self.cfg.vmae_batch_size,
            seq_len=total_len,
            pred_len=total_len,
        )
        vmae = ITransformerModel(
            model_args,
            cat_mode="E_cat",
            mask_rate=self.cfg.mask_rate,
        ).float().to(self.device)

        dataset = TensorDataset(x_anchor, y_anchor, x_mark_anchor, y_mark_anchor)
        loader = DataLoader(
            dataset,
            batch_size=self.cfg.vmae_batch_size,
            shuffle=True,
            num_workers=self.cfg.num_workers,
            drop_last=True,
        )
        optimizer = optim.Adam(vmae.parameters(), lr=self.cfg.vmae_lr)
        vmae.train()
        for epoch in range(self.cfg.vmae_epochs):
            epoch_loss = 0.0
            step = 0
            for batch_x, batch_y, batch_x_mark, batch_y_mark in loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                batch_x_mark = batch_x_mark.to(self.device)
                batch_y_mark = batch_y_mark.to(self.device)
                vmae_input, vmae_mark = self._build_vmae_sequence(
                    batch_x,
                    batch_y,
                    batch_x_mark,
                    batch_y_mark,
                )
                dec_inp = torch.zeros_like(vmae_input)

                optimizer.zero_grad()
                x_hat, kl_loss = vmae.reconstruction(vmae_input, vmae_mark, dec_inp, vmae_mark)
                rec_loss = F.mse_loss(x_hat, vmae_input)
                loss = rec_loss + self.cfg.vmae_kl_beta * kl_loss.mean()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                step += 1
            mean_loss = epoch_loss / max(step, 1)
            print(f"[vmae] epoch {epoch + 1}/{self.cfg.vmae_epochs} loss={mean_loss:.6f}")

        if self.cfg.save_checkpoints:
            torch.save(vmae.state_dict(), os.path.join(self.output_dir, "vmae_stage_b.pth"))
        return vmae

    def _prepare_masked_context(
        self,
        vmae: ITransformerModel,
        batch_x: torch.Tensor,
        batch_x_mark: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if vmae.use_norm:
            means = batch_x.mean(1, keepdim=True).detach()
            x_norm = batch_x - means
            stdev = torch.sqrt(torch.var(x_norm, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_norm = x_norm / stdev
        else:
            means = None
            stdev = None
            x_norm = batch_x

        bsz, seq_len, n_vars = x_norm.shape
        x_mask = vmae.random_mask(x_norm.clone(), bsz, seq_len, mask_rate=vmae.mask_rate)
        enc_embed_mask = vmae.mask_enc_embedding(x_mask, batch_x_mark)
        enc_out_mask, _ = vmae.encoder(enc_embed_mask, attn_mask=None)
        _, mu, log_var = vmae.prior_vae_encoder.encoder_forward(enc_embed_mask)
        return {
            "enc_out_mask": enc_out_mask,
            "mu": mu,
            "log_var": log_var,
            "means": means,
            "stdev": stdev,
            "n_vars": torch.tensor(n_vars, device=batch_x.device),
        }

    def _decode_with_prior_sample(
        self,
        vmae: ITransformerModel,
        ctx: Dict[str, torch.Tensor],
        z: torch.Tensor,
    ) -> torch.Tensor:
        enc_out_mask = ctx["enc_out_mask"]
        if vmae.cat_mode == "E_cat":
            cat = torch.cat((enc_out_mask, z), dim=2)
        else:
            cat = torch.cat((enc_out_mask, z), dim=1)

        n_vars = int(ctx["n_vars"].item())
        dec = vmae.projector(cat).permute(0, 2, 1)[:, :, :n_vars]
        if vmae.use_norm:
            stdev = ctx["stdev"]
            means = ctx["means"]
            dec = dec * stdev[:, 0, :].unsqueeze(1).repeat(1, vmae.pred_len, 1)
            dec = dec + means[:, 0, :].unsqueeze(1).repeat(1, vmae.pred_len, 1)
        return dec

    @staticmethod
    def _gaussian_log_prob(z: torch.Tensor, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        var = torch.exp(log_var).clamp_min(1e-8)
        log_two_pi = math.log(2 * math.pi)
        log_prob = -0.5 * ((z - mu) ** 2 / var + log_var + log_two_pi)
        return log_prob.sum(dim=(1, 2))

    def _zoo_variance_reward(
        self,
        generated_sequence: torch.Tensor,
        original_sequence: torch.Tensor,
        x_mark: torch.Tensor,
        y_mark: torch.Tensor,
        y_target: torch.Tensor,
    ) -> torch.Tensor:
        x_hat, y_hat, x_mark_hat, y_mark_hat = self._split_generated_pair(
            generated_sequence,
            x_mark,
            y_mark,
            y_target,
        )
        per_model_errors = []
        with torch.no_grad():
            for model in self.model_zoo:
                pred, true = self._forecast_batch(model, x_hat, y_hat, x_mark_hat, y_mark_hat)
                e = ((pred - true) ** 2).mean(dim=(1, 2))
                per_model_errors.append(e)
        error_matrix = torch.stack(per_model_errors, dim=1)
        variance = torch.var(error_matrix, dim=1, unbiased=False)
        rec_err = ((generated_sequence - original_sequence) ** 2).mean(dim=(1, 2)) + self.cfg.reward_eps
        f_value = variance / rec_err
        reward = torch.sigmoid(self.cfg.reward_eta * f_value)
        return reward

    def _grpo_finetune_prior(self, vmae: ITransformerModel) -> ITransformerModel:
        self._set_seed(self._augment_seed())
        for param in vmae.parameters():
            param.requires_grad = False
        # Stage C keeps the posterior, data encoder, and decoder fixed and
        # only finetunes the prior network, matching the paper description.
        for param in vmae.prior_vae_encoder.parameters():
            param.requires_grad = True

        trainable_params = [p for p in vmae.parameters() if p.requires_grad]
        optimizer = optim.Adam(trainable_params, lr=self.cfg.grpo_lr)

        x_anchor, y_anchor, x_mark_anchor, y_mark_anchor, _ = self.anchor_tensors
        dataset = TensorDataset(x_anchor, y_anchor, x_mark_anchor, y_mark_anchor)
        loader = DataLoader(
            dataset,
            batch_size=self.cfg.vmae_batch_size,
            shuffle=True,
            num_workers=self.cfg.num_workers,
            drop_last=True,
        )

        vmae.train()
        for epoch in range(self.cfg.grpo_epochs):
            epoch_loss = 0.0
            step = 0
            for batch_x, batch_y, batch_x_mark, batch_y_mark in loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                batch_x_mark = batch_x_mark.to(self.device)
                batch_y_mark = batch_y_mark.to(self.device)

                vmae_input, vmae_mark = self._build_vmae_sequence(
                    batch_x,
                    batch_y,
                    batch_x_mark,
                    batch_y_mark,
                )
                ctx = self._prepare_masked_context(vmae, vmae_input, vmae_mark)
                mu = ctx["mu"]
                log_var = ctx["log_var"]
                std = torch.exp(0.5 * log_var)

                rewards = []
                log_probs = []
                for _ in range(self.cfg.grpo_group_size):
                    # The sampled latent is the GRPO action. Hold it constant
                    # when differentiating log pi_theta(z | m, t).
                    z = (mu + std * torch.randn_like(std)).detach()
                    generated_sequence = self._decode_with_prior_sample(vmae, ctx, z)
                    reward = self._zoo_variance_reward(
                        generated_sequence.detach(),
                        vmae_input,
                        batch_x_mark,
                        batch_y_mark,
                        batch_y,
                    )
                    log_prob = self._gaussian_log_prob(z, mu, log_var)
                    rewards.append(reward)
                    log_probs.append(log_prob)

                rewards_t = torch.stack(rewards, dim=0)
                log_probs_t = torch.stack(log_probs, dim=0)
                adv = (rewards_t - rewards_t.mean(dim=0, keepdim=True)) / (
                    rewards_t.std(dim=0, unbiased=False, keepdim=True) + 1e-6
                )
                loss = -(adv.detach() * log_probs_t).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                step += 1

            mean_loss = epoch_loss / max(step, 1)
            print(f"[grpo] epoch {epoch + 1}/{self.cfg.grpo_epochs} policy_loss={mean_loss:.6f}")

        if self.cfg.save_checkpoints:
            torch.save(vmae.state_dict(), os.path.join(self.output_dir, "vmae_stage_c_grpo.pth"))
        return vmae

    def _generate_augmented_tensors(
        self,
        vmae: ITransformerModel,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        self._set_seed(self._augment_seed())
        x_anchor, y_anchor, x_mark_anchor, y_mark_anchor, _ = self.anchor_tensors
        num_aug = int(self.fewshot_tensors[0].shape[0] * self.cfg.augmentation_multiplier)
        rng = np.random.default_rng(self._augment_seed())
        sampled_idx = rng.integers(0, x_anchor.shape[0], size=num_aug)
        sample_dataset = TensorDataset(
            x_anchor[sampled_idx],
            y_anchor[sampled_idx],
            x_mark_anchor[sampled_idx],
            y_mark_anchor[sampled_idx],
        )
        loader = DataLoader(
            sample_dataset,
            batch_size=self.cfg.vmae_batch_size,
            shuffle=False,
            num_workers=self.cfg.num_workers,
            drop_last=False,
        )

        aug_xs, aug_ys, aug_xms, aug_yms = [], [], [], []
        vmae.eval()
        with torch.no_grad():
            for batch_x, batch_y, batch_x_mark, batch_y_mark in loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                batch_x_mark = batch_x_mark.to(self.device)
                batch_y_mark = batch_y_mark.to(self.device)
                vmae_input, vmae_mark = self._build_vmae_sequence(
                    batch_x,
                    batch_y,
                    batch_x_mark,
                    batch_y_mark,
                )
                ctx = self._prepare_masked_context(vmae, vmae_input, vmae_mark)
                mu = ctx["mu"]
                log_var = ctx["log_var"]
                std = torch.exp(0.5 * log_var)
                z = mu + std * torch.randn_like(std)
                generated_sequence = self._decode_with_prior_sample(vmae, ctx, z)
                x_hat, y_hat, x_mark_hat, y_mark_hat = self._split_generated_pair(
                    generated_sequence,
                    batch_x_mark,
                    batch_y_mark,
                    batch_y,
                )
                aug_xs.append(x_hat.cpu())
                aug_ys.append(y_hat.cpu())
                aug_xms.append(x_mark_hat.cpu())
                aug_yms.append(y_mark_hat.cpu())

        aug_tensors = (
            torch.cat(aug_xs, dim=0),
            torch.cat(aug_ys, dim=0),
            torch.cat(aug_xms, dim=0),
            torch.cat(aug_yms, dim=0),
        )
        if self.cfg.save_checkpoints:
            torch.save(aug_tensors, os.path.join(self.output_dir, "augmented_samples.pt"))
        return aug_tensors

    def _evaluate_on_test(self, model: nn.Module) -> Dict[str, float]:
        test_loader = DataLoader(
            self.test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=self.cfg.num_workers,
            drop_last=False,
        )
        preds, trues = [], []
        model.eval()
        with torch.no_grad():
            for batch_x, batch_y, batch_x_mark, batch_y_mark in test_loader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                pred, true = self._forecast_batch(model, batch_x, batch_y, batch_x_mark, batch_y_mark)
                preds.append(pred.detach().cpu().numpy())
                trues.append(true.detach().cpu().numpy())

        preds_np = np.array(preds).reshape(-1, self.cfg.pred_len, preds[0].shape[-1])
        trues_np = np.array(trues).reshape(-1, self.cfg.pred_len, trues[0].shape[-1])
        mae, mse, rmse, mape, mspe = metric(preds_np, trues_np)
        return {
            "mae": float(mae),
            "mse": float(mse),
            "rmse": float(rmse),
            "mape": float(mape),
            "mspe": float(mspe),
        }

    def _save_result(self, result: Dict[str, float], filename: str, setup: str) -> str:
        result_path = os.path.join(self.output_dir, filename)
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "dataset": self.preset.name,
                    "setup": setup,
                    "config": asdict(self.cfg),
                    "result": result,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        return result_path

    def run_no_augmentation(self) -> Dict[str, float]:
        print(f"[start-noaug] dataset={self.preset.name} device={self.device}")
        print(f"[config-noaug] {json.dumps(asdict(self.cfg), ensure_ascii=False)}")
        self._load_standard_splits()
        print(
            f"[data-noaug] train={len(self.train_dataset)} fewshot={len(self.fewshot_dataset)} "
            f"val={len(self.val_dataset)} test={len(self.test_dataset)}"
        )

        model_args = self._build_model_args(
            enc_in=self.fewshot_tensors[0].shape[-1],
            lr=self.cfg.forecast_lr,
            batch_size=self.cfg.forecast_batch_size,
        )
        self._set_seed(self._forecast_seed())
        model = self._train_forecaster_original_style(
            train_dataset=self.fewshot_dataset,
            val_dataset=self.val_dataset,
            model_args=model_args,
            epochs=self.cfg.forecast_epochs,
            lr=self.cfg.forecast_lr,
            batch_size=self.cfg.forecast_batch_size,
            patience=self.cfg.forecast_patience,
            tag="noaug-forecast",
            checkpoint_name="forecast_noaug_best.pth",
        )
        result = self._evaluate_on_test(model)
        result_path = self._save_result(
            result=result,
            filename="result_no_augmentation.json",
            setup="few-shot-no-augmentation",
        )
        print(f"[done-noaug] dataset={self.preset.name} result={result} saved={result_path}")
        return result

    def run(self) -> Dict[str, float]:
        print(f"[start] dataset={self.preset.name} device={self.device}")
        print(f"[config] {json.dumps(asdict(self.cfg), ensure_ascii=False)}")

        self._load_standard_splits()
        print(
            f"[data] train={len(self.train_dataset)} fewshot={len(self.fewshot_dataset)} "
            f"val={len(self.val_dataset)} test={len(self.test_dataset)}"
        )

        self._build_model_zoo()
        self._identify_anchor_points()
        vmae = self._train_vmae()
        vmae = self._grpo_finetune_prior(vmae)

        aug_tensors = self._generate_augmented_tensors(vmae)
        combined_tensors = tuple(
            torch.cat([self.fewshot_tensors[i], aug_tensors[i]], dim=0) for i in range(4)
        )
        print(
            f"[train-final] original={self.fewshot_tensors[0].shape[0]} "
            f"aug={aug_tensors[0].shape[0]} total={combined_tensors[0].shape[0]}"
        )
        final_args = self._build_model_args(
            enc_in=combined_tensors[0].shape[-1],
            lr=self.cfg.forecast_lr,
            batch_size=self.cfg.forecast_batch_size,
        )
        combined_dataset = TensorDataset(*combined_tensors)
        self._set_seed(self._forecast_seed())
        final_model = self._train_forecaster_original_style(
            train_dataset=combined_dataset,
            val_dataset=self.val_dataset,
            model_args=final_args,
            epochs=self.cfg.forecast_epochs,
            lr=self.cfg.forecast_lr,
            batch_size=self.cfg.forecast_batch_size,
            patience=self.cfg.forecast_patience,
            tag="final-forecast",
            checkpoint_name="forecast_reaugment_best.pth",
        )
        result = self._evaluate_on_test(final_model)
        result_path = self._save_result(
            result=result,
            filename="result_reaugment.json",
            setup="few-shot-reaugment",
        )
        # Backward compatibility for previous scripts expecting result.json
        legacy_path = self._save_result(
            result=result,
            filename="result.json",
            setup="few-shot-reaugment",
        )
        print(f"[done] dataset={self.preset.name} result={result} saved={result_path}")
        print(f"[done] legacy copy saved={legacy_path}")
        return result


DEFAULT_PRESETS = DEFAULT_DATASETS
