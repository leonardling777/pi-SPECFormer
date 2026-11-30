"""A de novo peptide sequencing model."""

import logging
import heapq
import operator
import re
from typing import Any, Dict, List, Optional, Tuple, Union, Set
import einops

import depthcharge.masses
import numpy as np
import pytorch_lightning as pl
import torch
from torch.utils.tensorboard import SummaryWriter
from depthcharge.components import ModelMixin
from denovo.transformers import SpectrumEncoder

from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, roc_auc_score, confusion_matrix, \
    mean_squared_error
import os

from . import evaluate
from data import ms_io

logger = logging.getLogger("casanovo")


class Spec2Pep(pl.LightningModule, ModelMixin):
    """
    A Transformer model for de novo peptide sequencing.

    Use this model in conjunction with a pytorch-lightning Trainer.

    Parameters
    ----------
    dim_model : int
        The latent dimensionality used by the transformer model.
    n_head : int
        The number of attention heads in each layer. ``dim_model`` must be
        divisible by ``n_head``.
    dim_feedforward : int
        The dimensionality of the fully connected layers in the transformer
        model.
    n_layers : int
        The number of transformer layers.
    dropout : float
        The dropout probability for all layers.
    dim_intensity : Optional[int]
        The number of features to use for encoding peak intensity. The remaining
        (``dim_model - dim_intensity``) are reserved for encoding the m/z value.
        If ``None``, the intensity will be projected up to ``dim_model`` using a
        linear layer, then summed with the m/z encoding for each peak.
    custom_encoder : Optional[Union[SpectrumEncoder, PairedSpectrumEncoder]]
        A pretrained encoder to use. The ``dim_model`` of the encoder must be
        the same as that specified by the ``dim_model`` parameter here.
    max_length : int
        The maximum peptide length to decode.
    residues: Union[Dict[str, float], str]
        The amino acid dictionary and their masses. By default ("canonical) this
        is only the 20 canonical amino acids, with cysteine carbamidomethylated.
        If "massivekb", this dictionary will include the modifications found in
        MassIVE-KB. Additionally, a dictionary can be used to specify a custom
        collection of amino acids and masses.
    max_charge : int
        The maximum precursor charge to consider.
    precursor_mass_tol : float, optional
        The maximum allowable precursor mass tolerance (in ppm) for correct
        predictions.
    isotope_error_range : Tuple[int, int]
        Take into account the error introduced by choosing a non-monoisotopic
        peak for fragmentation by not penalizing predicted precursor m/z's that
        fit the specified isotope error: `abs(calc_mz - (precursor_mz - isotope * 1.00335 / precursor_charge)) < precursor_mass_tol`
    n_log : int
        The number of epochs to wait between logging messages.
    tb_summarywriter: Optional[str]
        Folder path to record performance metrics during training. If ``None``, don't
        use a ``SummaryWriter``.
    warmup_iters: int
        The number of warm up iterations for the learning rate scheduler.
    max_iters: int
        The total number of iterations for the learning rate scheduler.
    out_filename: Optional[str]
        The output file name for the prediction results.
    **kwargs : Dict
        Additional keyword arguments passed to the Adam optimizer.
    """

    def __init__(
            self,
            dim_model: int = 128,
            n_head: int = 8,
            dim_feedforward: int = 1024,
            n_layers: int = 1,
            dropout: float = 0.0,
            dim_intensity: Optional[int] = None,
            custom_encoder: Optional[SpectrumEncoder] = None,
            max_length: int = 100,
            residues: Union[Dict[str, float], str] = "canonical",
            max_charge: int = 5,
            precursor_mass_tol: float = 50,
            isotope_error_range: Tuple[int, int] = (0, 1),
            n_log: int = 10,
            config: dict = {},
            tb_summarywriter: Optional[
                torch.utils.tensorboard.SummaryWriter
            ] = None,
            warmup_iters: int = 100_000,
            max_iters: int = 600_000,
            out_writer: Optional[ms_io.MztabWriter] = None,
            **kwargs: Dict,
    ):
        super().__init__()

        # Build the model.
        if custom_encoder is not None:
            self.encoder = custom_encoder
        else:
            self.encoder = SpectrumEncoder(
                dim_model=dim_model,
                n_head=n_head,
                dim_feedforward=dim_feedforward,
                n_layers=n_layers,
                dropout=dropout,
                dim_intensity=dim_intensity,
            )
        self.decoder = torch.nn.Sequential(torch.nn.Linear(dim_model, 32),
                                           torch.nn.Dropout(0.25),
                                           torch.nn.ReLU(),
                                           torch.nn.Linear(32, 2))
        self.softmax = torch.nn.Softmax(-1)
        self.celoss = torch.nn.CrossEntropyLoss()
        # Optimizer settings.
        self.warmup_iters = warmup_iters
        self.max_iters = max_iters
        self.opt_kwargs = kwargs

        # Data properties.
        self.max_length = max_length
        self.residues = residues
        self.precursor_mass_tol = precursor_mass_tol
        self.isotope_error_range = isotope_error_range
        self.peptide_mass_calculator = depthcharge.masses.PeptideMass(
            self.residues
        )

        # Logging.
        self.n_log = n_log
        self._history = []
        if tb_summarywriter is not None:
            self.tb_summarywriter = SummaryWriter(tb_summarywriter)
        else:
            self.tb_summarywriter = tb_summarywriter

        # Output writer during predicting.
        self.out_writer = out_writer
        self.decoding = config['decoding']
        self.n_beams = config['n_beams']
        self.pretrained = config["pretrained"]
        self.encoder_lr = config["encoder_lr"]
        if self.encoder_lr == 0:
            for name, parameter in self.encoder.named_parameters():
                parameter.requries_grad = False
            logger.info("=> Flozen encoder")
        if not self.pretrained == None:
            self._init_encoder()

        #self.output_probility = []
        self.all_indexs = []

    def _init_encoder(self):

        logger.info("=> loading checkpoint '{}'".format(self.pretrained))
        checkpoint = torch.load(self.pretrained, map_location="cpu")

        # rename moco pre-trained keys
        state_dict = checkpoint['state_dict']
        if list(state_dict.keys())[0].startswith('module'):
            logger.info("=> loading no distribute checkpoint")
            prefix = "module.encoder_q."
        else:
            logger.info("=> loading distribute checkpoint")
            prefix = "encoder_q."
        for k in list(state_dict.keys()):
            # retain only encoder_q up to before the embedding layer
            if k.startswith(prefix) and not k.startswith(prefix + 'head'):
                # remove prefix
                state_dict[k[len(prefix):]] = state_dict[k]
            # delete renamed or unused k
            del state_dict[k]
        msg = self.encoder.load_state_dict(state_dict, strict=False)
        logger.info(msg)
        logger.info("=> loaded pre-trained model '{}'".format(self.pretrained))

    def _forward_step(
            self,
            spectra: torch.Tensor,
            truth: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        The forward learning step.

        Parameters
        ----------
        spectra : torch.Tensor of shape (n_spectra, n_peaks, 2)
            The spectra for which to predict peptide sequences.
            Axis 0 represents an MS/MS spectrum, axis 1 contains the peaks in
            the MS/MS spectrum, and axis 2 is essentially a 2-tuple specifying
            the m/z-intensity pair for each peak. These should be zero-padded,
            such that all of the spectra in the batch are the same length.
        precursors : torch.Tensor of size (n_spectra, 3)
            The measured precursor mass (axis 0), precursor charge (axis 1), and
            precursor m/z (axis 2) of each MS/MS spectrum.
        sequences : List[str] of length n_spectra
            The partial peptide sequences to predict.

        Returns
        -------
        scores : torch.Tensor of shape (n_spectra, length, n_amino_acids)
            The individual amino acid scores for each prediction.
        tokens : torch.Tensor of shape (n_spectra, length)
            The predicted tokens for each spectrum.
        """
        memories, mem_masks = self.encoder(spectra)
        pred = self.decoder(memories.mean(dim=1))
        return pred, truth

    def training_step(
            self,
            batch: Tuple[torch.Tensor, torch.Tensor],
            *args,
            mode: str = "train",
    ) -> torch.Tensor:
        """
        A single training step.

        Parameters
        ----------
        batch : Tuple[torch.Tensor, torch.Tensor, List[str]]
            A batch of (i) MS/MS spectra, (ii) precursor information, (iii)
            peptide sequences as torch Tensors.
        mode : str
            Logging key to describe the current stage.

        Returns
        -------
        torch.Tensor
            The loss of the training step.
        """
        pred, truth = self._forward_step(*batch)
#         import pdb
#         pdb.set_trace()
        loss = self.celoss(pred, truth)
        self.log(
            "CELoss",
            {mode: loss.detach()},
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        return loss

    def validation_step(
            self, batch: Tuple[torch.Tensor, torch.Tensor], *args
    ) -> torch.Tensor:
        """
        A single validation step.

        Parameters
        ----------
        batch : Tuple[torch.Tensor, torch.Tensor, List[str]]
            A batch of (i) MS/MS spectra, (ii) precursor information, (iii)
            peptide sequences.

        Returns
        -------
        torch.Tensor
            The loss of the validation step.
        """
        # Record the loss.
        pred, truth = self._forward_step(*batch)
        loss = self.celoss(pred, truth.flatten())
        mode = 'valid'
        self.log(
            "CELoss",
            {mode: loss.detach()},
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        result = self.calculate_metric(pred, truth)
        log_args = dict(on_step=False, on_epoch=True, sync_dist=True)
        self.log("acc", {"valid": result["acc"]}, **log_args)
        self.log("precision", {"valid": result["precision"]}, **log_args)
        self.log("recall", {"valid": result["recall"]}, **log_args)
        self.log("f1", {"valid": result["f1"]}, **log_args)

        return loss

    def calculate_metric(self, pred, truth):
#         import pdb
#         pdb.set_trace()
        result = {}
        pred = torch.softmax(pred, dim=1)[:, 1].cpu().data.numpy()
        truth = truth.cpu().data.numpy()
        acc = accuracy_score(truth, pred > 0.5)
        f1 = f1_score(truth, pred > 0.5)
        recall = recall_score(truth, pred > 0.5)
        precision = precision_score(truth, pred > 0.5)
        auc = roc_auc_score(truth, pred)
        confus_matrix = confusion_matrix(truth, pred > 0.5)
        result["acc"] = acc
        result["recall"] = recall
        result["precision"] = precision
        result["f1"] = f1
        result["auc"] = auc
        result["confu_matrix"] = confus_matrix
        return result

    def predict_step(
            self, batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor], *args
    ) -> Tuple[torch.Tensor, torch.Tensor, List[str], torch.Tensor]:
        """
        A single prediction step.

        Parameters
        ----------
        batch : Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            A batch of (i) MS/MS spectra, (ii) precursor information, (iii)
            spectrum identifiers as torch Tensors.

        Returns
        -------
        spectrum_idx : torch.Tensor
            The spectrum identifiers.
        precursors : torch.Tensor
            Precursor information for each spectrum.
        peptides : List[str]
            The predicted peptide sequences for each spectrum.
        aa_scores : torch.Tensor of shape (n_spectra, length, n_amino_acids)
            The individual amino acid scores for each prediction.
        """
        spectra = batch[0]
        memories, mem_masks = self.encoder(spectra)
        pred = self.decoder(memories.mean(dim=1))
#         import pdb
#         pdb.set_trace()
#         pred = torch.argmax(pred, dim=1).detach().cpu().numpy()
        pred = self.softmax(pred)[:,1].detach().cpu().numpy()
        indexs = list(pred)
        self.all_indexs += indexs
        #self.output_probility.append(memories.detach().cpu().numpy())

    def on_train_epoch_end(self) -> None:
        """
        Log the training loss at the end of each epoch.
        """
        train_loss = self.trainer.callback_metrics["CELoss"]["train"].detach()
        self._history[-1]["train"] = train_loss
        self._log_history()

    def on_validation_epoch_end(self) -> None:
        """
        Log the validation metrics at the end of each epoch.
        """
        callback_metrics = self.trainer.callback_metrics
        metrics = {
            "epoch": self.trainer.current_epoch,
            "valid": callback_metrics["CELoss"]["valid"].detach(),
            "valid_precision": callback_metrics["precision"]["valid"].detach(),
            "valid_acc": callback_metrics["acc"]["valid"].detach(),
            "valid_recall": callback_metrics["recall"]["valid"].detach(),
            "valid_f1": callback_metrics["f1"]["valid"].detach(),
        }
        self._history.append(metrics)
        self._log_history()

    def on_predict_epoch_end(
            self, results: List[List[Tuple[np.ndarray, List[str], torch.Tensor]]]
    ) -> None:
        """
        Write the predicted peptide sequences and amino acid scores to the
        output file.
        """
        with open('predictions.txt', 'w') as f:
            for index in self.all_indexs:
                f.write(f'{index}\n')
        #np.save("output_probility.npy", np.concatenate(self.output_probility))
        print('Finished!')

    def _log_history(self) -> None:
        """
        Write log to console, if requested.
        """
        # Log only if all output for the current epoch is recorded.
        if len(self._history) > 0 and len(self._history[-1]) == 7:
            if len(self._history) == 1:
                logger.info(
                    "Epoch\tTrain loss\tValid loss\tprecision\tacc\trecall\tf1"
                )
            metrics = self._history[-1]
            if metrics["epoch"] % self.n_log == 0:
                logger.info(
                    "%i\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f",
                    metrics["epoch"] + 1,
                    metrics.get("train", np.nan),
                    metrics.get("valid", np.nan),
                    metrics.get("valid_precision", np.nan),
                    metrics.get("valid_acc", np.nan),
                    metrics.get("valid_recall", np.nan),
                    metrics.get("valid_f1", np.nan),
                )
                if self.tb_summarywriter is not None:
                    for descr, key in [
                        ("loss/train_crossentropy_loss", "train"),
                        ("loss/dev_crossentropy_loss", "valid"),
                        ("eval/dev_precision", "valid_precision"),
                        ("eval/dev_acc", "valid_acc"),
                        ("eval/dev_recall", "valid_recall"),
                        ("eval/dev_f1", "valid_f1"),
                    ]:
                        self.tb_summarywriter.add_scalar(
                            descr,
                            metrics.get(key, np.nan),
                            metrics["epoch"] + 1,
                        )

    def configure_optimizers(
            self,
    ) -> Tuple[torch.optim.Optimizer, Dict[str, Any]]:
        """
        Initialize the optimizer.

        This is used by pytorch-lightning when preparing the model for training.

        Returns
        -------
        Tuple[torch.optim.Optimizer, Dict[str, Any]]
            The initialized Adam optimizer and its learning rate scheduler.
        """
        parameters = [
            {
                "params": self.encoder.parameters(),
                "lr": self.encoder_lr,
            },
            {
                "params": self.decoder.parameters(),
                "lr": self.opt_kwargs["lr"],
            },
        ]
        optimizer = torch.optim.Adam(parameters, **self.opt_kwargs)
        # Apply learning rate scheduler per step.
        lr_scheduler = CosineWarmupScheduler(
            optimizer, warmup=self.warmup_iters, max_iters=self.max_iters
        )
        return [optimizer], {"scheduler": lr_scheduler, "interval": "step"}


class CosineWarmupScheduler(torch.optim.lr_scheduler._LRScheduler):
    """
    Learning rate scheduler with linear warm up followed by cosine shaped decay.

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
        Optimizer object.
    warmup : int
        The number of warm up iterations.
    max_iters : torch.optim
        The total number of iterations.
    """

    def __init__(
            self, optimizer: torch.optim.Optimizer, warmup: int, max_iters: int
    ):
        self.warmup, self.max_iters = warmup, max_iters
        super().__init__(optimizer)

    def get_lr(self):
        lr_factor = self.get_lr_factor(epoch=self.last_epoch)
        return [base_lr * lr_factor for base_lr in self.base_lrs]

    def get_lr_factor(self, epoch):
        if epoch >= (self.max_iters - 5000):
            lr_factor = self.lr_factor
        else:
            lr_factor = 0.5 * (1 + np.cos(np.pi * epoch / self.max_iters))
            if epoch <= self.warmup:
                lr_factor *= epoch / self.warmup
            self.lr_factor = lr_factor
        return lr_factor


def _calc_mass_error(
        calc_mz: float, obs_mz: float, charge: int, isotope: int = 0
) -> float:
    """
    Calculate the mass error in ppm between the theoretical m/z and the observed
    m/z, optionally accounting for an isotopologue mismatch.

    Parameters
    ----------
    calc_mz : float
        The theoretical m/z.
    obs_mz : float
        The observed m/z.
    charge : int
        The charge.
    isotope : int
        Correct for the given number of C13 isotopes (default: 0).

    Returns
    -------
    float
        The mass error in ppm.
    """
    return (calc_mz - (obs_mz - isotope * 1.00335 / charge)) / obs_mz * 10 ** 6


def _aa_pep_score(aa_scores: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Calculate amino acid and peptide-level confidence score from the raw amino
    acid scores.

    The peptide score is the mean of the raw amino acid scores. The amino acid
    scores are the mean of the raw amino acid scores and the peptide score.

    Parameters
    ----------
    aa_scores : np.ndarray
        Amino acid level confidence scores.

    Returns
    -------
    aa_scores : np.ndarray
        The amino acid scores.
    peptide_score : float
        The peptide score.
    """
    peptide_score = np.mean(aa_scores)
    aa_scores = (aa_scores + peptide_score) / 2
    return aa_scores, peptide_score
