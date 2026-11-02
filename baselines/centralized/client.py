"""Centralized baseline of splitrca.

splitrca fits one forecaster per service node on that node's own features.
The centralized baseline instead fits ONE forecaster on the concatenation of
every service node's features (registry order), so the model sees all nodes
jointly — as a central collector with access to all telemetry would.

The joint prediction is split back into per-node slices and scored with the
same ReconstructionMethod, so infer() yields exactly the records RCAClient
produces and detection, RCA, reporting and node-loss-map dumps are reused
unchanged from model/client.py.
"""

import numpy as np
import torch

from model.client import RCAClient, present_in_run

# Key of the single joint model in node_models / weights. run_env selects best
# weights per key of per_node_val_loss, so the joint model is selected by the
# overall validation reconstruction error.
CENTRAL_KEY = "centralized"

# Windows per forward/backward pass. The joint [windows, window_size, F_joint]
# input does not fit on a GPU at once; chunking gives the same gradient.
WINDOW_CHUNK = 128


class CentralizedRCAClient(RCAClient):
    def __init__(
        self,
        model,
        client_id,
        client_name,
        train_size,
        dataLoader,
        optimizer,
        scheduler,
        node_registry,
        args,
        split_report,
        node_feature_indices,
    ):
        missing = [n for n in node_registry if n not in node_feature_indices]
        if missing:
            raise ValueError(f"No feature indices for registry node(s): {missing}")
        super().__init__(
            {CENTRAL_KEY: model},
            client_id,
            client_name,
            train_size,
            dataLoader,
            {CENTRAL_KEY: optimizer},
            node_registry,
            args,
            split_report=split_report,
            node_feature_indices=node_feature_indices,
            node_schedulers={CENTRAL_KEY: scheduler},
        )
        # Column range of every node in the joint feature vector.
        self.node_slices = {}
        start = 0
        for name in node_registry:
            width = len(node_feature_indices[name])
            self.node_slices[name] = slice(start, start + width)
            start += width
        self.num_joint_features = start

    def _joint_series(self, x, sample):
        """[T, N, F] tensor of `sample` -> ([T, F_joint] joint series, [N_registry] present).

        A registry node absent from this sample (present_in_run) is not
        present: its columns are zero — the normalized mean — and it is
        excluded from the loss and from every score, as in splitrca.
        """
        joint = x.new_zeros((x.shape[0], self.num_joint_features))
        present = torch.zeros(len(self.node_registry), dtype=torch.bool)
        for reg_idx, name in enumerate(self.node_registry):
            feat_idx = self.node_feature_indices[name]
            if not present_in_run(sample, name, feat_idx):
                continue
            joint[:, self.node_slices[name]] = x[:, sample.node_info[name][0], feat_idx]
            present[reg_idx] = True
        return joint, present

    @staticmethod
    def _node_output(raw_output, sl):
        """The slice of the joint model output belonging to one node."""
        if isinstance(raw_output, tuple):
            raise ValueError(
                "The centralized baseline supports deterministic models only."
            )
        return raw_output[..., sl]

    def _windows(self, joint):
        """[T, F] -> [T - window_size + 1, window_size, F] input windows."""
        return joint.unfold(0, self.args.window_size, 1).permute(0, 2, 1)

    def train(self, local_epoch):
        model = self.node_models[CENTRAL_KEY]
        optimizer = self.node_optimizers[CENTRAL_KEY]
        scheduler = self.node_schedulers[CENTRAL_KEY]
        device = self.args.device
        window_size = self.args.window_size
        model.train()

        train_fault_counts = {}
        train_fault_losses = {}

        for ep in range(local_epoch):
            epoch_loss_sum = 0.0
            epoch_count = 0

            for sample in self.dataLoader["train"]:
                sample = sample[0]
                x = sample.x.to(device)
                fault_idx = (sample.y == 1).nonzero(as_tuple=True)[0]
                if fault_idx.numel() == 0:
                    raise RuntimeError(
                        f"No injection point for the sample {sample.root_cause, sample.fault_type, sample.run}"
                    )
                t_f = fault_idx[0].item()
                ft = sample.fault_type
                if ep == 0:
                    train_fault_counts[ft] = train_fault_counts.get(ft, 0) + 1
                    train_fault_losses.setdefault(ft, [])

                if self.args.aug_baseline_shift:
                    x = self._baseline_shift(sample, x)

                # Same normal segment as splitrca: x[: t_f - 10]
                joint, present = self._joint_series(x[: t_f - 10], sample)
                if not present.any():
                    raise RuntimeError(
                        f"No registry node present in training sample {sample.run}"
                    )

                optimizer.zero_grad()
                windows = self._windows(joint)
                horizon = self.recon_method.horizon
                # Windows that have a full horizon of targets (as in compute()).
                num_valid = joint.shape[0] - window_size - horizon + 1
                if num_valid < 1:
                    raise RuntimeError(f"Normal segment too short in sample {sample.run}")
                loss = 0.0
                for start in range(0, num_valid, WINDOW_CHUNK):
                    end = min(start + WINDOW_CHUNK, num_valid)
                    raw_output = model(windows[start:end])
                    target = joint[window_size + start : window_size + end + horizon - 1]
                    # Mean over present nodes of each node's loss: the same
                    # per-node objective splitrca optimizes, summed jointly.
                    node_losses = [
                        self.recon_method.compute(
                            self._node_output(raw_output, self.node_slices[name]),
                            target[:, self.node_slices[name]],
                        )[0]
                        for reg_idx, name in enumerate(self.node_registry)
                        if present[reg_idx]
                    ]
                    # Weight by chunk share so the summed gradient equals the full-batch one.
                    chunk_loss = torch.stack(node_losses).mean() * (end - start) / num_valid
                    chunk_loss.backward()
                    loss += chunk_loss.detach()

                for name, p in model.named_parameters():
                    if p.grad is not None and not torch.isfinite(p.grad).all():
                        raise RuntimeError(f"Gradient became NaN/Inf: {name}")
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                for name, p in model.named_parameters():
                    if not torch.isfinite(p).all():
                        raise RuntimeError(f"Parameter became NaN/Inf: {name}")

                epoch_loss_sum += loss.item()
                epoch_count += 1
                if ep == 0:
                    train_fault_losses[ft].append(loss.item())

            if epoch_count == 0:
                raise RuntimeError(f"{self.name}: training loader is empty")
            epoch_loss = epoch_loss_sum / epoch_count
            scheduler.step(epoch_loss)
            self.train_stats["trainLosses"].append(epoch_loss)

            self.latest_train_metrics = {
                "counts": train_fault_counts,
                "losses": {ft: float(np.mean(v)) for ft, v in train_fault_losses.items()},
            }

    def infer(self, loader_name="val", sample_indices=None):
        """Same records as RCAClient.infer(), from one joint forward pass.
        sample_indices: if given, only these samples are run."""
        model = self.node_models[CENTRAL_KEY]
        model.eval()
        device = self.args.device
        window_size = self.args.window_size
        horizon = self.recon_method.horizon
        num_registry = len(self.node_registry)

        with torch.no_grad():
            for sample_idx, sample in enumerate(self.dataLoader[loader_name]):
                if not sample:
                    continue
                if sample_indices is not None and sample_idx not in sample_indices:
                    continue
                sample = sample[0]
                seq = sample.x.to(device)
                fault_idx = (sample.y == 1).nonzero(as_tuple=True)[0]
                if fault_idx.numel() == 0:
                    raise RuntimeError(
                        f"No injection point for the sample {sample.root_cause, sample.fault_type, sample.run}"
                    )
                t_fault = fault_idx[0].item()
                node_info = sample.node_info

                joint, present = self._joint_series(seq, sample)
                windows = self._windows(joint)
                raw_output = torch.cat(
                    [
                        model(windows[s : s + WINDOW_CHUNK])
                        for s in range(0, windows.shape[0], WINDOW_CHUNK)
                    ]
                )
                target = joint[window_size:]
                usable_len = seq.shape[0] - window_size - horizon + 1
                num_features = seq.shape[2]

                mu_h = torch.zeros((usable_len, num_registry, num_features), device=device)
                mu_full = torch.zeros(
                    (usable_len, num_registry, horizon, num_features), device=device
                )
                extra_h = {
                    key: torch.zeros((usable_len, num_registry, num_features), device=device)
                    for key in self.recon_method.extra_field_names
                }
                per_step_nll = torch.zeros((usable_len, num_registry), device=device)
                for reg_idx, name in enumerate(self.node_registry):
                    if not present[reg_idx]:
                        continue
                    sl = self.node_slices[name]
                    feat_idx = self.node_feature_indices[name]
                    node_raw = self._node_output(raw_output, sl)
                    _, score, mu, extra = self.recon_method.compute(node_raw, target[:, sl])
                    mu_h[:, reg_idx, feat_idx] = mu
                    mu_full[:, reg_idx][:, :, feat_idx] = (
                        self.recon_method.full_prediction(node_raw, target.shape[0])
                    )
                    for key, val in extra.items():
                        extra_h[key][:, reg_idx, feat_idx] = val
                    per_step_nll[:, reg_idx] = score

                yield {
                    "sample_idx": sample_idx,
                    "sample": sample,
                    "seq": seq,
                    "t_fault": t_fault,
                    "onset_gt": t_fault - window_size,
                    "node_info": node_info,
                    "present": present,
                    "per_step_nll": per_step_nll.cpu(),
                    "mu_h": mu_h,
                    "mu_full": mu_full,
                    "extra_h": extra_h,
                }

    @staticmethod
    def _select_on_joint_loss(results):
        """Key the model-selection loss by the single joint model."""
        results = dict(results)
        results["per_node_val_loss"] = {CENTRAL_KEY: results["val_rec_loss"]}
        return results

    def reconstruction_loss(self, loader_name="val", eval_from_step=None):
        return self._select_on_joint_loss(
            super().reconstruction_loss(loader_name, eval_from_step)
        )

    def evaluate(self, loader_name="val", log_file=None, csv_file=None, save_dir=None):
        return self._select_on_joint_loss(
            super().evaluate(
                loader_name=loader_name,
                log_file=log_file,
                csv_file=csv_file,
                save_dir=save_dir,
            )
        )
